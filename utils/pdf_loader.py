"""PDF ingestion: reads a PDF and returns a list of LangChain Documents."""
from pathlib import Path

import streamlit as st

from config import UPLOAD_DIR
from utils.naming import sanitize_name


@st.cache_data(show_spinner=False)
def load_pdf(file_bytes: bytes, filename: str):
    """Parse a PDF and return one Document per page.

    Results are cached by (file_bytes, filename) so re-uploading the same
    file never re-parses it within the same session.
    """
    from langchain_core.documents import Document
    from pypdf import PdfReader

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_name(Path(filename).stem) + Path(filename).suffix.lower()
    file_path = UPLOAD_DIR / safe_name
    file_path.write_bytes(file_bytes)

    reader = PdfReader(str(file_path))
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": str(file_path), "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]
