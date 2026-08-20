"""File-name sanitisation and ChromaDB collection-name helpers."""
import hashlib
import re


def sanitize_name(text: str) -> str:
    """Replace characters that are unsafe in file names with underscores."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text).strip("_") or "file"


def overlap_for_chunk_size(chunk_size: int) -> int:
    """Return 10 % of chunk_size as overlap, with a floor of 20 characters."""
    return max(20, round(chunk_size * 0.1))


def collection_name_for(
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    similarity_metric: str,
) -> str:
    """Return a deterministic, Chroma-compliant (≤ 63 char) collection name."""
    descriptor = f"{model_name}|{chunk_size}|{chunk_overlap}|{similarity_metric}"
    return "col_" + hashlib.md5(descriptor.encode()).hexdigest()[:16]
