"""Retrieval helpers: cross-encoder re-ranking and parameter resolution."""
import streamlit as st

from utils.naming import overlap_for_chunk_size


@st.cache_resource(show_spinner=False)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_docs(docs, question: str, top_k: int) -> list:
    """Re-rank `docs` by relevance to `question` and return the top `top_k`."""
    reranker = get_reranker()
    pairs = [(question, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:top_k]]


def resolve_params(mode: str, value, fixed: dict) -> tuple:
    """Map the selected varying value to (model_name, chunk_size, overlap, metric)."""
    if mode == "Similarity Metric":
        return fixed["model_name"], fixed["chunk_size"], fixed["chunk_overlap"], value
    if mode == "Chunk Size":
        return fixed["model_name"], value, overlap_for_chunk_size(value), fixed["similarity_metric"]
    if mode == "Embedding Model":
        return value, fixed["chunk_size"], fixed["chunk_overlap"], fixed["similarity_metric"]
    raise ValueError(f"Unknown comparison mode: {mode!r}")
