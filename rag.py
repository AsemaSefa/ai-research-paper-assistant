"""rag.py - PDF -> chunks -> hybrid retrieval -> answer from a Groq-hosted LLM."""
import os
import re

import faiss
import numpy as np
import pymupdf
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"
TARGET_WORDS = 150   # approximate chunk size
N_CHUNKS = 5         # chunks passed to the LLM

SYSTEM_PROMPT = (
    
    "You answer questions about a research paper using only the context provided. "
    "If the context does not contain the answer, say so. Be concise and accurate. "
    "Keep any conditions the paper attaches to a claim. "
    "Write math in plain text (for example PE(pos, 2i) = sin(pos / 10000^(2i/d_model))), "
    "never in LaTeX."
    )

HEADING = re.compile(r"\d{1,2}(?:\.\d{1,2})*\s+[A-Z][A-Za-z0-9 ,&()\-–]*")


# ---------- Models ----------
def load_models():
    embedder = SentenceTransformer(EMBED_MODEL)
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    client = Groq(api_key=key)
    return embedder, client


# ---------- PDF -> chunks ----------
def clean_text(text):
    text = re.sub(r"-\s*\n\s*", "", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_blocks(pdf_bytes):
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    blocks = []
    for page_number, page in enumerate(doc, start=1):
        for block in page.get_text("blocks"):
            y0, raw_text, block_type = block[1], block[4], block[6]
            if block_type != 0:
                continue
            text = clean_text(raw_text)
            if not text:
                continue
            if re.fullmatch(r"\d{1,3}", text) and y0 > page.rect.height * 0.9:
                continue
            blocks.append({"page": page_number, "text": text})
    doc.close()
    return blocks


def is_heading(text):
    if len(text) > 80 or HEADING.fullmatch(text) is None:
        return False
    # Running headers are usually ALL CAPS ("65 CHAPTER THREE"); real headings are not
    letters = [ch for ch in text if ch.isalpha()]
    return not (letters and all(ch.isupper() for ch in letters))

def build_chunks(blocks):
    chunks = []
    current, words, section = [], 0, "Document text"

    def flush():
        nonlocal current, words
        if current and words >= 5:
            chunks.append({
                "chunk_id": len(chunks),
                "section": section,
                "pages": sorted({b["page"] for b in current}),
                "text": "\n\n".join(b["text"] for b in current),
            })
        current, words = [], 0

    for block in blocks:
        text = block["text"]
        if text.lower() == "references":
            break
        if is_heading(text):
            flush()
            section = text
            continue
        n = len(text.split())
        if current and words + n > TARGET_WORDS:
            flush()
        current.append(block)
        words += n
    flush()
    return chunks


# ---------- Indexing ----------
def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*", text.lower())


def build_index(chunks, embedder):
    embeddings = embedder.encode(
        [c["text"] for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    return {"chunks": chunks, "faiss": faiss_index, "bm25": bm25}


# ---------- Retrieval ----------
def hybrid_search(query, index, embedder, top_k=N_CHUNKS, candidate_k=10, rrf_k=60):
    chunks = index["chunks"]
    candidate_k = min(candidate_k, len(chunks))

    query_vec = embedder.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    _, dense_ids = index["faiss"].search(query_vec, candidate_k)

    bm25_scores = index["bm25"].get_scores(tokenize(query))
    bm25_ids = np.argsort(bm25_scores)[::-1][:candidate_k]

    rrf = {}
    for rank, idx in enumerate(dense_ids[0], start=1):
        if idx != -1:
            rrf[int(idx)] = rrf.get(int(idx), 0) + 1 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_ids, start=1):
        rrf[int(idx)] = rrf.get(int(idx), 0) + 1 / (rrf_k + rank)

    best = sorted(rrf, key=rrf.get, reverse=True)[:top_k]
    return [chunks[i] for i in best]


# ---------- Generation ----------
def answer_question(question, index, embedder, client, n_chunks=N_CHUNKS):
    used = hybrid_search(question, index, embedder, top_k=n_chunks)
    if re.search(r"\b(title|author|authors|abstract|written by)\b", question.lower()):
        first = index["chunks"][0]
        if first not in used:
            used = [first] + used[: n_chunks - 1]    
    context = "\n\n".join(
        f"[Section: {c['section']} | Pages: {c['pages']}]\n{c['text']}" for c in used
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"},
        ],
        max_tokens=1000,   # reasoning models spend some tokens thinking
        temperature=0.2,
    )
    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        answer = "The model returned an empty answer. Please try again."

    sources = []
    for c in used:
        source = (c["section"], c["pages"])
        if source not in sources:
            sources.append(source)

    return {"question": question, "answer": answer, "sources": sources}


# ---------- Quick terminal test ----------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print('Usage: python rag.py "paper.pdf" "your question"')
        sys.exit(1)

    pdf_path, question = sys.argv[1], sys.argv[2]
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    print("Loading embedding model...")
    embedder, client = load_models()

    chunks = build_chunks(extract_blocks(pdf_bytes))
    print(f"Built {len(chunks)} chunks")

    index = build_index(chunks, embedder)
    result = answer_question(question, index, embedder, client)

    print("\nQuestion:", result["question"])
    print("Answer:  ", result["answer"])
    print("Sources:")
    for section, pages in result["sources"]:
        print(f"  - {section} | Pages: {pages}")