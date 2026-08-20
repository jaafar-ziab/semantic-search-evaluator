"""Central configuration: project-wide paths and model/option constants."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")
GEMINI_API_KEY: str | None = os.getenv("API_KEY")

# Filesystem paths
VECTOR_STORE_DIR = BASE_DIR / "vector_store" / "chroma"
UPLOAD_DIR       = BASE_DIR / "uploads"
QUESTIONS_FILE   = BASE_DIR / "eval_questions.json"
RESULTS_DIR      = BASE_DIR / "results"

# Pipeline options
EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/gtr-t5-base",
    "sentence-transformers/gtr-t5-large",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]
SIMILARITY_METRICS   = ["cosine", "l2", "ip"]
CHUNK_SIZE_OPTIONS   = [300, 500, 800, 1000, 1500, 2000]
