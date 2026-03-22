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
    page_icon="🛡️",
    initial_sidebar_state="expanded",
)

st.title("🛡️ X-RAG: Universal Policy & Insurance Auditor")
st.caption(
    "Upload any insurance or policy PDF — health, motor, life, travel, home, "
    "corporate, government scheme — and ask questions in plain English."
)
st.markdown("---")


# ── Sidebar ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("📂 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload Policy PDF",
        type="pdf",
        help="Supports health, motor, life, travel, home, liability, and govt-scheme PDFs.",
    )

    if uploaded_file:
        data_dir = "data"
        os.makedirs(data_dir, exist_ok=True)
        file_path = os.path.join(data_dir, uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if st.button("🚀 Process Document", use_container_width=True):
            # Wipe previous session so a new PDF starts fresh
            for key in ("retriever", "messages", "doc_name", "chunk_count"):
                st.session_state.pop(key, None)

            with st.spinner("Parsing & indexing policy…"):
                embeddings = get_embeddings()
                chunks = process_pdf(file_path)
                st.session_state.retriever = setup_retrieval(
                    chunks,
                    embeddings,
                    k=st.session_state.get("top_k", 7),
                )
                st.session_state.doc_name = uploaded_file.name
                st.session_state.chunk_count = len(chunks)

            st.success(f"✅ Ready! {len(chunks)} chunks indexed from **{uploaded_file.name}**")

    # Show loaded doc badge
    if "doc_name" in st.session_state:
        st.info(
            f"📄 **Loaded:** {st.session_state.doc_name}  \n"
            f"🔢 {st.session_state.get('chunk_count', '?')} chunks"
        )

    st.markdown("---")
    st.header("⚙️ Retrieval Settings")

    use_hyde = st.toggle(
        "🔍 Query Expansion (HyDE)",
        value=True,
        help="Generates a hypothetical policy excerpt to improve retrieval accuracy.",
    )
    use_rerank = st.toggle(
        "📊 Reranker",
        value=True,
        help="Re-scores retrieved chunks with a cross-encoder for better precision.",
    )
    use_streaming = st.toggle(
        "⚡ Stream Response",
        value=True,
        help="Show the answer token by token as it generates.",
    )

    top_k = st.slider("Chunks to retrieve (k)", min_value=3, max_value=15, value=8)
    st.session_state["top_k"] = top_k

    rerank_top = st.slider("Chunks after reranking", min_value=2, max_value=8, value=5)
    context_tokens = st.slider(
        "Max context tokens",
        min_value=1000, max_value=8000, value=4000, step=500,
        help="Larger = more policy text sent to the LLM, but slower.",
    )

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("X-RAG · Powered by LLaMA-3.3-70b via Groq + FAISS + BGE Embeddings")


# ── Session state init ─────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ── Main chat loop ─────────────────────────────────────────────────────────

if user_query := st.chat_input("Ask anything about your policy…"):

    # ── Guard: API key ─────────────────────────────────────────────────────
    if not GROQ_API_KEY:
        st.error(
            "🔑 **API key not found.**  \n"
            "Add `GROQ_API_KEY` to your `.env` file or Streamlit secrets and restart."
        )
        st.stop()

    # ── Guard: document loaded ─────────────────────────────────────────────
    if "retriever" not in st.session_state:
        st.warning("⚠️ Please upload a PDF and click **Process Document** first.")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):

        # ── Step 1: Query expansion via HyDE ──────────────────────────────
        retrieval_query = user_query
        if use_hyde:
            with st.spinner("Expanding query with HyDE…"):
                retrieval_query = expand_query(user_query, GROQ_API_KEY)

        # ── Step 2: Retrieve relevant chunks ──────────────────────────────
        docs = st.session_state.retriever.invoke(retrieval_query)

        if not docs:
            st.warning(
                "No relevant sections found in the policy for your question.  \n"
                "Try rephrasing, or check that the document was processed correctly."
            )
            st.stop()

        # ── Step 3: Rerank ────────────────────────────────────────────────
        if use_rerank:
            reranker = get_reranker()
            docs = rerank(user_query, docs, reranker, top_k=rerank_top)

        # ── Step 4: Build token-aware context ────────────────────────────
        formatted_context = build_context(docs, max_tokens=context_tokens)

        # ── Step 5: Generate answer ───────────────────────────────────────
        if use_streaming:
            answer = st.write_stream(
                generate_answer_streaming(user_query, formatted_context, GROQ_API_KEY)
            )
        else:
            with st.spinner("Generating answer…"):
                answer = generate_answer(user_query, formatted_context, GROQ_API_KEY)
            st.markdown(answer)

        # ── Step 6: Source evidence expander ─────────────────────────────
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

        # Persist answer in history
        st.session_state.messages.append({"role": "assistant", "content": answer})
