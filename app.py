import os

import streamlit as st

from rag import answer_question, build_chunks, build_index, extract_blocks, load_models

st.set_page_config(
    page_title="AI Research Paper Assistant",
    layout="centered",
)

# Restrained styling: tighter spacing, hide default menu and footer
st.markdown(
    """
    <style>
        #MainMenu, footer {visibility: hidden;}
        .block-container {padding-top: 2.5rem; max-width: 820px;}
        h1 {font-weight: 600; letter-spacing: -0.01em;}
        h3 {font-weight: 600; margin-top: 1.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# On Streamlit Cloud the key comes from st.secrets; locally from the environment
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return load_models()


@st.cache_resource(show_spinner="Reading and indexing the paper...", max_entries=3)
def get_index(pdf_bytes):
    embedder, _ = get_models()
    chunks = build_chunks(extract_blocks(pdf_bytes))
    return build_index(chunks, embedder) if chunks else None


st.title("AI Research Paper Assistant")
st.caption(
    "Upload a research paper and ask questions about it. Answers are grounded "
    "in the paper and cite the section and pages they came from."
)

uploaded = st.file_uploader("Research paper (PDF)", type="pdf")

if uploaded is None:
    st.info("Upload a PDF to begin.")
    st.stop()
import pymupdf
with pymupdf.open(stream=uploaded.getvalue(), filetype="pdf") as _doc:
    if len(_doc) > 60:
        st.error(f"This PDF has {len(_doc)} pages. Please upload a paper of 60 pages or fewer.")
        st.stop()
try:
    embedder, client = get_models()
except RuntimeError as e:
    st.error(str(e))
    st.stop()

index = get_index(uploaded.getvalue())
if index is None:
    st.error("Could not extract any text. Scanned PDFs (images only) are not supported.")
    st.stop()

col1, col2 = st.columns(2)

col1, col2 = st.columns([3, 1])
col1.markdown(f"**Document**  \n{uploaded.name}")
col2.markdown(f"**Indexed passages**  \n{len(index['chunks'])}")
with st.form("ask"):
    question = st.text_input(
        "Question",
        placeholder="For example: Why does the Transformer use positional encoding?",
    )
    submitted = st.form_submit_button("Submit", type="primary")

if submitted and question.strip():
    with st.spinner("Searching the paper and composing an answer..."):
        try:
            result = answer_question(question, index, embedder, client)
        except Exception as e:
            st.error(f"The language model request failed: {e}")
            st.stop()

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources")
    has_sections = any(s != "Document text" for s, _ in result["sources"])
    table = {"Pages": [", ".join(str(p) for p in pages) for _, pages in result["sources"]]}
    if has_sections:
        table = {"Section": [s for s, _ in result["sources"]], **table}
    st.table(table)
   

st.divider()
st.caption(
    "Retrieval: FAISS and BM25 fused with Reciprocal Rank Fusion. "
    "The question and retrieved passages are sent to a hosted language model (Groq)."
)