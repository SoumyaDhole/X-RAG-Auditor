import hashlib
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _compute_hash(chunks: list[Document]) -> str:
    """
    Stable hash derived from every chunk's text + page metadata.
    """
    fingerprint = "".join(
        f"{c.page_content}{c.metadata.get('page', '')}" for c in chunks
    )
    return hashlib.md5(fingerprint.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def setup_retrieval(
    chunks: list[Document],
    embeddings,
    cache_dir: str = "faiss_index",
    k: int = 15, # INCREASED: from 7 to 15 to ensure 'Exclusions' are captured
):
    """
    Build or load a FAISS vector store, then return a retriever.

    Parameters
    ----------
    k : number of chunks to return per query (default increased to 15)
    """
    doc_hash = _compute_hash(chunks)
    index_path = os.path.join(cache_dir, doc_hash)

    if os.path.exists(index_path):
        print(f"[retrieval] Loading cached FAISS index from '{index_path}'")
        vector_db = FAISS.load_local(
            index_path,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        print(f"[retrieval] Building new FAISS index ({len(chunks)} chunks)…")
        vector_db = FAISS.from_documents(chunks, embeddings)
        os.makedirs(index_path, exist_ok=True)
        vector_db.save_local(index_path)
        print(f"[retrieval] Index saved to '{index_path}'")

    # MMR (Maximal Marginal Relevance) helps avoid redundant "General Coverage" chunks
    # so that "Exclusions" and "Waiting Periods" have a better chance to appear.
    retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": min(len(chunks), max(k * 4, 60)), # INCREASED pool size
            "lambda_mult": 0.5,   # Slightly more diversity to capture different sections
        },
    )
    return retriever


def rerank(
    query: str,
    docs: list[Document],
    reranker_model,
    top_k: int = 10, # INCREASED: from 4 to 10 to give LLM more context
) -> list[Document]:
    """
    Re-score retrieved chunks with a cross-encoder and return the top-k.
    """
    if not docs:
        return []

    # Prepare pairs for the Cross-Encoder
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker_model.predict(pairs)

    # Sort by score and take the top_k
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    top = [doc for _, doc in ranked[:top_k]]

    print(
        f"[retrieval] Reranked {len(docs)} → {len(top)} chunks "
        f"(top score: {ranked[0][0]:.3f})"
    )
    return top
