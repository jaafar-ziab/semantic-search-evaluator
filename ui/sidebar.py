"""Sidebar: all pipeline configuration widgets. Returns a config dict."""
import streamlit as st

from config import CHUNK_SIZE_OPTIONS, EMBEDDING_MODELS, SIMILARITY_METRICS


def render_sidebar() -> dict:
    """Render all sidebar controls and return the current configuration."""
    with st.sidebar:
        st.header("⚙️ Configuration")

        mode = st.radio(
            "Dimension to compare",
            options=["Similarity Metric", "Chunk Size", "Embedding Model"],
            help="Vary one dimension; all others stay fixed so the chart isolates its effect.",
        )

        # --- Varying parameter ---
        st.subheader("Varying parameter")
        if mode == "Similarity Metric":
            varying_values = st.multiselect(
                "Metrics to compare",
                SIMILARITY_METRICS,
                default=["cosine", "l2"],
                help="cosine = angular distance · l2 = Euclidean · ip = dot product",
            )
        elif mode == "Chunk Size":
            varying_values = st.multiselect(
                "Chunk sizes to compare",
                CHUNK_SIZE_OPTIONS,
                default=[500, 1000],
            )
        else:
            varying_values = st.multiselect(
                "Embedding models to compare",
                EMBEDDING_MODELS,
                default=EMBEDDING_MODELS[:2],
            )

        # --- Fixed parameters ---
        st.subheader("Fixed parameters")
        fixed: dict = {}

        if mode != "Embedding Model":
            fixed["model_name"] = st.selectbox("Embedding model", EMBEDDING_MODELS)

        if mode != "Chunk Size":
            fixed["chunk_size"]    = st.slider("Chunk size (chars)", 300, 2000, 1000, 100)
            fixed["chunk_overlap"] = st.slider("Chunk overlap (chars)", 0, 500, 200, 50)

        if mode != "Similarity Metric":
            fixed["similarity_metric"] = st.selectbox("Similarity metric", SIMILARITY_METRICS)

        # --- Search settings ---
        st.subheader("Search settings")
        search_k       = st.selectbox("Retrieved chunks (k)", [1, 3, 5, 10], index=1)
        streaming      = st.checkbox("Stream generated answer", value=True)
        delay_seconds  = st.slider(
            "Delay between questions (s)", 0, 10, 4,
            help="Pause between API calls to stay within the Gemini free-tier rate limit.",
        )

        # --- Evaluation & retrieval ---
        st.subheader("Evaluation & Retrieval")
        eval_method = st.radio(
            "Evaluation method",
            options=["Self-scoring", "RAGAS"],
            help=(
                "**Self-scoring** — LLM grades its own answer (1 API call/question, faster).\n\n"
                "**RAGAS** — Independent metrics: Faithfulness, Answer Relevancy, "
                "Context Precision, Context Recall (~4 API calls/question, more reliable)."
            ),
        )

        use_reranking = st.checkbox(
            "Enable cross-encoder re-ranking",
            value=False,
            help=(
                "Fetch a larger candidate pool from ChromaDB, then re-rank with "
                "`cross-encoder/ms-marco-MiniLM-L-6-v2` before passing chunks to the LLM."
            ),
        )

        if use_reranking:
            pool_min       = search_k + 2
            retrieval_pool = st.slider(
                "Retrieval pool size",
                min_value=pool_min,
                max_value=50,
                value=max(min(search_k * 3, 30), pool_min),
                help=f"Fetch this many chunks, then re-rank to the top {search_k}.",
            )
        else:
            retrieval_pool = search_k

        st.divider()
        st.caption("Built with LangChain · ChromaDB · RAGAS · Streamlit")

    return {
        "mode":           mode,
        "varying_values": varying_values,
        "fixed":          fixed,
        "search_k":       search_k,
        "streaming":      streaming,
        "delay_seconds":  delay_seconds,
        "eval_method":    eval_method,
        "use_reranking":  use_reranking,
        "retrieval_pool": retrieval_pool,
    }
