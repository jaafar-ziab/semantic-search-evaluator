"""Tests for rag/retriever.py — only the pure resolve_params function."""
import pytest

# resolve_params has no Streamlit dependency at call-time, but the module
# imports streamlit at the top level for @st.cache_resource. We mock
# streamlit before importing the module so the decorator is a no-op.
import sys
from unittest.mock import MagicMock

# Provide a minimal streamlit stub so the module-level import succeeds.
st_stub = MagicMock()
st_stub.cache_resource = lambda **kw: (lambda f: f)
sys.modules.setdefault("streamlit", st_stub)

from rag.retriever import resolve_params  # noqa: E402


FIXED = {
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "similarity_metric": "cosine",
}


class TestResolveParams:
    def test_similarity_metric_mode_swaps_metric(self):
        model, chunk, overlap, metric = resolve_params("Similarity Metric", "l2", FIXED)
        assert metric == "l2"
        assert model == FIXED["model_name"]
        assert chunk == FIXED["chunk_size"]
        assert overlap == FIXED["chunk_overlap"]

    def test_chunk_size_mode_swaps_chunk_and_recalculates_overlap(self):
        model, chunk, overlap, metric = resolve_params("Chunk Size", 1000, FIXED)
        assert chunk == 1000
        assert overlap == 100  # 10% of 1000
        assert model == FIXED["model_name"]
        assert metric == FIXED["similarity_metric"]

    def test_chunk_size_mode_overlap_floor(self):
        # 10% of 100 = 10, floor should give 20
        _, _, overlap, _ = resolve_params("Chunk Size", 100, FIXED)
        assert overlap == 20

    def test_embedding_model_mode_swaps_model(self):
        new_model = "sentence-transformers/all-mpnet-base-v2"
        model, chunk, overlap, metric = resolve_params("Embedding Model", new_model, FIXED)
        assert model == new_model
        assert chunk == FIXED["chunk_size"]
        assert overlap == FIXED["chunk_overlap"]
        assert metric == FIXED["similarity_metric"]

    def test_unknown_mode_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown comparison mode"):
            resolve_params("Invalid Mode", "anything", FIXED)

    def test_returns_four_tuple(self):
        result = resolve_params("Similarity Metric", "ip", FIXED)
        assert len(result) == 4

    def test_all_similarity_metrics(self):
        for metric in ("cosine", "l2", "ip"):
            _, _, _, m = resolve_params("Similarity Metric", metric, FIXED)
            assert m == metric
