# Architecture

## Overview

The dashboard implements a **Retrieval-Augmented Generation (RAG)** pipeline and exposes every tuneable parameter as a UI control so you can experimentally measure how each one affects answer quality.

## Data Flow

```
PDF upload
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  Ingestion                                                  │
│                                                             │
│  PdfReader → pages → RecursiveCharacterTextSplitter         │
│                           │                                 │
│                           ▼  chunks                         │
│                   HuggingFaceEmbeddings                     │
│                           │                                 │
│                           ▼  vectors                        │
│                     ChromaDB collection                     │
│              (one collection per configuration)             │
└─────────────────────────────────────────────────────────────┘
    │
    ▼  user query (from eval_questions.json)
┌─────────────────────────────────────────────────────────────┐
│  Retrieval                                                  │
│                                                             │
│  ChromaDB similarity search  →  top-N candidates            │
│                                        │                    │
│              (optional) CrossEncoder re-ranking             │
│                                        │                    │
│                                   top-k chunks              │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  Generation & Evaluation                                    │
│                                                             │
│  Gemini 2.5 Flash Lite  →  answer                           │
│                                │                            │
│             ┌──────────────────┴──────────────────┐         │
│             │ Self-scoring mode  │  RAGAS mode     │        │
│             │                   │                  │        │
│      LLM grades own answer  RAGAS framework        │        │
│      (7 criteria, 0-10)     (4 metrics, 0-10)      │        │
│             └──────────────────┬──────────────────┘         │
│                                ▼                            │
│                         scores dict                         │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
Aggregate → bar chart + summary table + CSV download
```

## Key Design Decisions

### One ChromaDB collection per configuration
Each unique combination of `(model, chunk_size, overlap, metric)` gets its own collection, identified by an MD5 hash of those parameters. This means you can switch between configurations in the UI without re-indexing everything.

### Lazy imports
Heavy libraries (`langchain_huggingface`, `chromadb`, `langchain_chroma`, `ragas`) are imported inside the functions that use them, not at module load time. This reduces Streamlit's cold-start time from ~15 s to ~2 s.

### `@st.cache_resource` for models
LLM, embedding models, the ChromaDB client, and the cross-encoder are each wrapped in `@st.cache_resource`. They are constructed once per session and reused across reruns, avoiding expensive repeated loads.

### RAGAS score scaling
RAGAS natively returns scores on [0, 1]. They are multiplied by 10 so they appear on the same 0–10 axis as self-scoring results, making the two evaluation methods visually comparable.

## File Reference

| File / Package | Role |
|---|---|
| `app.py` | Streamlit entry-point: multi-doc upload, question editor, run button, history panel |
| `pipeline.py` | LLM loader, answer generation, evaluation dispatch, `run_evaluation()` orchestrator |
| `config.py` | Central constants: filesystem paths, model lists, API key loading |
| `main.py` | CLI entry point (`python main.py` / `uv run main.py`) |
| `pyproject.toml` | Dependencies and build metadata |
| `eval_questions.json` | Ground-truth Q&A pairs used for evaluation |
| `.env` | API key (gitignored) |
| `vector_store/` | ChromaDB persistent storage (gitignored) |
| `uploads/` | Uploaded PDFs (gitignored) |
| `results/` | Timestamped CSV exports from each run (gitignored) |
| **`rag/` — retrieval package** | |
| `rag/indexer.py` | ChromaDB client, embedding model loader, PDF indexing |
| `rag/retriever.py` | Cross-encoder re-ranker, `resolve_params()` for dimension comparison |
| **`evaluation/` — scoring package** | |
| `evaluation/constants.py` | Criterion lists and "unable to answer" phrase set |
| `evaluation/prompts.py` | System prompts for self-scoring and RAGAS answer modes |
| `evaluation/self_scorer.py` | Parse LLM combined response, aggregate per-criterion scores |
| `evaluation/ragas_scorer.py` | RAGAS 0.2.x wrapper; scales 0-1 scores to 0-10 |
| **`ui/` — presentation package** | |
| `ui/sidebar.py` | Sidebar controls; returns full config dict |
| `ui/charts.py` | Grouped bar chart and radar/spider chart builders |
| `ui/results.py` | Results panel: summary table, charts, CSV + PDF download |
| **`utils/` — shared helpers** | |
| `utils/naming.py` | File-name sanitisation, `overlap_for_chunk_size()`, collection name hash |
| `utils/pdf_loader.py` | Cached PDF loader (`pypdf` + `langchain_core.documents`) |
| `utils/history.py` | Save and load timestamped run history CSVs |
| **`tests/` — test suite** | |
| `tests/test_naming.py` | Unit tests for `utils/naming.py` |
| `tests/test_self_scorer.py` | Unit tests for `evaluation/self_scorer.py` |
| `tests/test_retriever.py` | Unit tests for `rag/retriever.py` (`resolve_params`) |
| `tests/test_history.py` | Unit tests for `utils/history.py` |
| `tests/test_constants.py` | Sanity checks for `evaluation/constants.py` |
