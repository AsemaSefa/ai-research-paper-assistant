# AI Research Paper Assistant

A Retrieval-Augmented Generation (RAG) app that answers questions about a research paper and cites the section and pages each answer came from. Upload a PDF, ask a question, and get a grounded answer with sources.

**Live demo:** https://ai-research-papers-assistant.streamlit.app/

## How it works

1. **Extract**: PyMuPDF reads the PDF page by page and removes page numbers and the reference list.
2. **Chunk**: Numbered section headings (for example "3.5 Positional Encoding") are detected and the text is split into passages of about 150 words. Each passage keeps its section and page numbers. If a paper has no numbered headings, citations fall back to page numbers only.
3. **Index**: Passages are embedded with `all-MiniLM-L6-v2` and stored in FAISS. A BM25 keyword index is built alongside it.
4. **Retrieve**: Each question is searched with both semantic and keyword search, and the rankings are merged with Reciprocal Rank Fusion.
5. **Generate**: The top passages are sent to a Groq-hosted LLM (`openai/gpt-oss-20b`) with instructions to answer only from the context.
6. **Cite**: The answer is shown with the sections and pages of the passages used.

## Tech stack

Python, Streamlit, PyMuPDF, Sentence Transformers, FAISS, rank-bm25, Groq API.

## Run locally

```bash
git clone https://github.com/asemasefa/ai-research-paper-assistant.git
cd ai-research-paper-assistant
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` containing your own key from console.groq.com:

```toml
GROQ_API_KEY = "your_key_here"
```

Then run `streamlit run app.py`.

## Evaluation

Tested on _Attention Is All You Need_. I first built the generator with FLAN-T5-base (local), then switched to a hosted LLM.

| Question                                                    | FLAN-T5-base                                      | Groq gpt-oss-20b                                                |
| ----------------------------------------------------------- | ------------------------------------------------- | --------------------------------------------------------------- |
| Why does the Transformer use positional encoding?           | Good                                              | Good                                                            |
| What is the purpose of multi-head attention?                | Wrong focus (described encoder-decoder attention) | Good                                                            |
| How does the decoder prevent attending to future positions? | Correct but terse                                 | Good, complete                                                  |
| Why is self-attention faster than recurrent layers?         | Correct condition, incomplete                     | Complete on parallelism, but overclaims on per-layer complexity |

Also tested on a Tiv-culture paper: definitions and comparisons worked, and a question about Benue State's population correctly returned "the context does not provide" it.

Questions whose answers are not in the paper (for example Benue State's population, or the Tiv word for "farm") correctly returned "the context does not provide" instead of an invented answer.

## Lessons learned

- Retrieval finding the right section does not guarantee a good answer. The generator is a separate point of failure.
- FLAN-T5's 512-token limit silently cut off the question in my prompts. Trimming the context instead fixed one failed answer.
- A stronger hosted model fixed most weak answers, but can add small inferences beyond the paper.

## Limitations

- Section names are detected only for numbered, non-all-caps headings; otherwise citations show pages only.
- Scanned (image-only) PDFs are not supported.
- Weak passages can appear among the sources, and sources are listed in retrieval order.
- Text extraction can garble ligatures in some PDFs, which hurts keyword matching.
- The question and retrieved passages are sent to Groq. Do not upload confidential documents.
- The public demo may be rate-limited.

## Author

asemasefa
