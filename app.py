import streamlit as st
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from src.ingestion import process_pdf
from src.retrieval import setup_retrieval, rerank
from src.generator import (
    generate_answer_streaming,
    generate_answer,
    build_context,
    expand_query,
)

load_dotenv()

# ── API key: Streamlit secrets → .env fallback ─────────────────────────────
try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


# ── Cached heavy model loaders (once per session) ──────────────────────────

@st.cache_resource(show_spinner="Loading embedding model…")
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource(show_spinner="Loading reranker model…")
def get_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


# ── Page config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="X-RAG Policy Auditor",
    layout="wide",
    page_icon="🔍",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    body {background-color: #0F0F1A; color: #E5E5F7; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;}
    .stApp {background-color: #0F0F1A; color: #E5E5F7;}
    .stButton>button, .css-1emrehy.edgvbvh3 {background-color: #6C63FF; color: white; border: 1px solid #574ED7; border-radius: 8px; padding: 10px 14px;}
    .stButton>button:hover, .css-1emrehy.edgvbvh3:hover {background-color: #5a50e6; color: #ffffff; transform: translateY(-1px);}
    .stTextInput>div>div>input, .stTextArea>div>div>textarea, .stSlider>div>div>input {background-color: #1E1F34; color: #E5E5F7; border: 1px solid #4D4F6C; border-radius: 8px;}
    .css-16huue1 {background-color: #121330; border: 1px solid #2E2F4F; border-radius: 12px; padding: 15px; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);}
    .card-grid {display: grid; grid-template-columns: repeat(3, minmax(140px, 1fr)); gap: 12px;}
    .card {background-color: #152A56; border: 1px solid #6C63FF; border-radius: 14px; padding: 16px; color: #F4F6FF;}
    .card h4 {margin: 0; font-size: 14px; color: #A8ACFF;}
    .card p {margin: 4px 0 0; font-size: 20px; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state init (MUST be before any widget or tab renders) ──────────

if "messages" not in st.session_state:
    st.session_state.messages = []

if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "top_k" not in st.session_state:
    st.session_state.top_k = 8

# ── Header ─────────────────────────────────────────────────────────────────

st.markdown("<div style='text-align: center; margin-bottom: 20px;'>", unsafe_allow_html=True)
st.markdown("<h1 style='color: #FFFFFF; margin: 0;'>🔍 X-RAG: Universal Policy & Insurance Auditor</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='color: #C7C7FF; font-size: 1rem; margin-top: 4px;'>Upload a policy PDF, tune retrieval, and ask questions in simple English.</p>",
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("<h2 style='color:#6C63FF;'>📂 Control Panel</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#C7C7FF;'>Set retrieval options and manage your session.</p>", unsafe_allow_html=True)

    use_hyde = st.checkbox("🔍 Query Expansion (HyDE)", value=True, help="Generates a hypothetical policy excerpt to improve retrieval accuracy.")
    use_rerank = st.checkbox("📊 Reranker", value=True, help="Re-scores retrieved chunks with a cross-encoder for better precision.")
    use_streaming = st.checkbox("⚡ Stream Response", value=True, help="Show the answer token by token as it generates.")

    top_k = st.slider("Chunks to retrieve (k)", min_value=3, max_value=15, value=st.session_state.top_k)
    st.session_state.top_k = top_k

    rerank_top = st.slider("Chunks after reranking", min_value=2, max_value=8, value=5)
    context_tokens = st.slider("Max context tokens", min_value=1000, max_value=8000, value=4000, step=500, help="Larger = more policy text sent to the LLM, but slower.")

    st.markdown("---")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.success("Chat history cleared.")
        st.rerun()

    st.markdown("---")
    st.caption("X-RAG · Powered by LLaMA-3.3-70b via Groq + FAISS + BGE Embeddings")


# ── Main layout with tabs ───────────────────────────────────────────────────

upload_tab, audit_tab, results_tab = st.tabs(["📤 Upload", "🧾 Audit", "📈 Results"])

with upload_tab:
    col1, col2 = st.columns([1, 3])
    with col1:
        uploaded_file = st.file_uploader(
            "Upload Policy PDF",
            type="pdf",
            help="Supports health, motor, life, travel, home, liability, and govt-scheme PDFs.",
        )
        if uploaded_file:
            data_dir = "data"
            os.makedirs(data_dir, exist_ok=True)
            file_path = os.path.join(data_dir, uploaded_file.name)

            with st.spinner("Saving uploaded file…"):
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            st.success(f"Uploaded `{uploaded_file.name}` successfully.")

            if st.button("🚀 Process Document", use_container_width=True):
                for key in ("retriever", "doc_name", "chunk_count"):
                    st.session_state.pop(key, None)
                st.session_state.messages = []

                with st.spinner("Parsing & indexing policy…"):
                    embeddings = get_embeddings()
                    chunks = process_pdf(file_path)
                    st.session_state.retriever = setup_retrieval(
                        chunks,
                        embeddings,
                        k=st.session_state.top_k,
                    )
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.chunk_count = len(chunks)

                st.success(f"✅ Ready! {len(chunks)} chunks indexed from **{uploaded_file.name}**")

    with col2:
        st.markdown("<div class='card-grid'>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='card'><h4>📄 Document</h4><p>{st.session_state.get('doc_name', 'None')}</p></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='card'><h4>🔢 Chunks</h4><p>{st.session_state.get('chunk_count', 0)}</p></div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


with audit_tab:
    if not st.session_state.get("doc_name"):
        st.warning("Please upload + process a document first in the Upload tab.")
    else:
        if query := st.text_input("Ask anything about your policy…", key="query_input"):
            st.session_state.messages.append({"role": "user", "content": query})

            with st.spinner("Analyzing query and retrieving relevant context…"):
                retrieval_query = query
                if use_hyde:
                    retrieval_query = expand_query(query, GROQ_API_KEY)

                docs = st.session_state.retriever.invoke(retrieval_query)

                if not docs:
                    st.error("No relevant sections found. Rephrase the query or re-check the document.")
                    st.stop()

                if use_rerank:
                    reranker = get_reranker()
                    docs = rerank(query, docs, reranker, top_k=rerank_top)

                formatted_context = build_context(docs, max_tokens=context_tokens)

                if use_streaming:
                    answer = st.write_stream(generate_answer_streaming(query, formatted_context, GROQ_API_KEY))
                else:
                    with st.spinner("Generating answer…"):
                        answer = generate_answer(query, formatted_context, GROQ_API_KEY)
                    st.markdown(answer)

            with st.expander("🔍 Retrieved Evidence (Sources)", expanded=False):
                for i, doc in enumerate(docs):
                    page = doc.metadata.get("page", "?")
                    hint = doc.metadata.get("section_hint", "")
                    label = f"**Source {i + 1} — Page {page}**"
                    if hint:
                        label += f"  ·  *{hint}*"
                    st.write(label)
                    st.caption(doc.page_content[:600] + ("…" if len(doc.page_content) > 600 else ""))
                    st.markdown("---")

            st.success("Audit answer generated successfully.")
            st.session_state.messages.append({"role": "assistant", "content": answer})


with results_tab:
    st.markdown("<h3>Chat History</h3>", unsafe_allow_html=True)

    if not st.session_state.messages:
        st.info("No queries yet. Head to the Audit tab to ask questions.")
    else:
        for msg in st.session_state.messages:
            role_icon = "👤" if msg["role"] == "user" else "🤖"
            st.markdown(f"**{role_icon} {msg['role'].title()}**: {msg['content']}")

    st.markdown("---")
    st.markdown("<h3>Metrics</h3>", unsafe_allow_html=True)
    st.markdown("<div class='card-grid'>", unsafe_allow_html=True)
    st.markdown(f"<div class='card'><h4>📄 Doc</h4><p>{st.session_state.get('doc_name', 'None')}</p></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='card'><h4>🔢 Chunks</h4><p>{st.session_state.get('chunk_count', 0)}</p></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='card'><h4>🧾 Queries</h4><p>{len([m for m in st.session_state.messages if m['role'] == 'user'])}</p></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)