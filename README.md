# RAG Evaluation Dashboard

A Streamlit application for benchmarking **Retrieval-Augmented Generation (RAG)** pipeline configurations. Upload any PDF, choose one dimension to vary (similarity metric, chunk size, or embedding model), and the dashboard runs your evaluation questions through each configuration and scores the answers — giving you data-driven evidence for which setup works best.

---

## Features

| Feature                       | Details                                                                    |
| ----------------------------- | -------------------------------------------------------------------------- |
| **Multi-dimension comparison**| Compare similarity metrics, chunk sizes, or embedding models side by side  |
| **Dual evaluation modes**     | Self-scoring (fast) or independent RAGAS metrics (reliable)                |
| **Cross-encoder re-ranking**  | Optional second-stage retrieval using `ms-marco-MiniLM-L-6-v2`            |
| **Interactive visualisation** | Grouped bar chart + radar chart + summary table + CSV + PDF export         |
| **Streamed answers**          | Token-by-token streaming of generated answers                              |
| **Fast startup**              | Lazy imports keep cold-start time under 2 seconds                          |
| **Free to run**               | All models run locally; only the Gemini API call has a (generous) free tier|

---

## How It Works

```
PDF  →  chunk  →  embed  →  ChromaDB
                                │
              question  →  similarity search
                                │
                    (optional) cross-encoder re-rank
                                │
                        Gemini generates answer
                                │
                Self-scoring  ──┬──  RAGAS
               7 criteria       │   4 metrics
                                │
             bar chart + radar chart + CSV + PDF
```

See [`docs/architecture.md`](docs/architecture.md) for the full design walkthrough.

---

## Evaluation Methods

### Self-scoring (default)

The same LLM that answered the question also grades itself on 7 criteria (0–10):

Relevancy · Correctness · Completeness · Faithfulness · Clarity · Conciseness · Context Understanding

Fast (1 API call per question) but scores tend to be inflated.

### RAGAS (recommended)

An independent evaluation framework that uses separate LLM calls to judge each metric objectively (0–10, scaled from the native 0–1):

| Metric                 | What it measures                                                          |
| ---------------------- | ------------------------------------------------------------------------- |
| **Faithfulness**       | Does the answer stay grounded in the retrieved context?                   |
| **Answer Relevancy**   | How directly does the answer address the question?                        |
| **Context Precision**  | Are the retrieved chunks relevant to the question?                        |
| **Context Recall**     | Do the retrieved chunks cover everything in the ground truth?             |

Slower (~4 API calls per question) but far more trustworthy.

---

## Quick Start

### 1. Prerequisites

- Python 3.14+
- [`uv`](https://docs.astral.sh/uv/) package manager
- A free [Google Gemini API key](https://aistudio.google.com/app/apikey)

### 2. Clone and install

```bash
git clone https://github.com/jaafar-ziab/semantic-search-evaluator
cd semantic_search_engine
uv sync
```

### 3. Configure

```bash
cp .env.example .env
# Edit .env and paste your Gemini API key
```

### 4. Add evaluation questions

Edit `eval_questions.json` to add your own question/answer pairs:

```json
{
  "questions": [
    {
      "id": 1,
      "question": "What is ...?",
      "answer": "The ground truth answer for evaluation."
    }
  ]
}
```

### 5. Run

```bash
uv run main.py
```

The app opens automatically at `http://localhost:8501`.

---

## Usage Guide

1. **Upload a PDF** using the file uploader on the main page.
2. **Choose a dimension** to compare in the sidebar (Similarity Metric, Chunk Size, or Embedding Model).
3. **Select values** to compare (e.g. cosine vs l2 vs ip).
4. **Set fixed parameters** — the parameters you are *not* varying stay constant so the chart isolates only the effect of your chosen dimension.
5. **Choose evaluation method** — Self-scoring for a quick run, RAGAS for reliable scores.
6. **(Optional) Enable re-ranking** — increases retrieval quality at the cost of a few extra seconds per question.
7. **Click "Run Evaluation"** and watch results stream in.
8. **Download the CSV** for further analysis.

---

## Project Structure

```
semantic_search_engine/
├── app.py                      # Streamlit entry-point: upload, editor, run, history
├── pipeline.py                 # LLM loader, answer generation, evaluation dispatch
├── config.py                   # Central paths and model constants
├── main.py                     # CLI entry point (uv run main.py)
├── pyproject.toml              # Dependencies and build metadata
├── eval_questions.json         # Ground-truth Q&A pairs
├── .env                        # API key (not committed)
├── .env.example                # Template — copy to .env
├── .gitignore
├── CHANGELOG.md
├── docs/
│   └── architecture.md         # Design decisions and data-flow diagram
├── rag/
│   ├── indexer.py              # ChromaDB client, embedding model, PDF indexing
│   └── retriever.py            # Cross-encoder re-ranker, resolve_params()
├── evaluation/
│   ├── constants.py            # Criterion lists and phrase sets
│   ├── prompts.py              # LLM system prompts
│   ├── self_scorer.py          # Parse LLM response, aggregate scores
│   └── ragas_scorer.py         # RAGAS 0.2.x wrapper (0-10 scaled)
├── ui/
│   ├── sidebar.py              # Sidebar controls and config dict
│   ├── charts.py               # Bar chart and radar chart builders
│   └── results.py              # Results panel, CSV + PDF export
├── utils/
│   ├── naming.py               # Name sanitisation, collection hash
│   ├── pdf_loader.py           # Cached PDF loader
│   └── history.py              # Save/load timestamped run history
├── tests/
│   ├── test_naming.py
│   ├── test_self_scorer.py
│   ├── test_retriever.py
│   ├── test_history.py
│   └── test_constants.py
├── uploads/                    # Uploaded PDFs (auto-created, gitignored)
├── vector_store/               # ChromaDB data (auto-created, gitignored)
└── results/                    # Run history CSVs (auto-created, gitignored)
```

---

## Configuration Reference

### Embedding models

| Model                                      | Strengths                                              |
| ------------------------------------------ | ------------------------------------------------------ |
| `all-MiniLM-L6-v2`                         | Fastest, good general-purpose baseline                 |
| `all-mpnet-base-v2`                        | Better quality, slightly slower                        |
| `gtr-t5-base`                              | Strong on longer documents                             |
| `gtr-t5-large`                             | Highest quality of the set, slowest                   |
| `paraphrase-multilingual-MiniLM-L12-v2`   | Best for non-English or mixed-language documents      |

### Similarity metrics

| Metric   | When to use                                                  |
| -------- | ------------------------------------------------------------ |
| `cosine` | Default — normalised embeddings, scale-invariant            |
| `l2`     | Euclidean distance — sensitive to magnitude                  |
| `ip`     | Dot product — fastest, best when vectors are pre-normalised |

### Chunk size guidance

| Chunk size  | Best for                                      |
| ----------- | --------------------------------------------- |
| 300–500     | Precise fact retrieval, short answers         |
| 800–1000    | Balanced (recommended starting point)         |
| 1500–2000   | Summaries, context-heavy answers              |

---

## Rate Limits (Gemini Free Tier)

| Limit                  | Value                  |
| ---------------------- | ---------------------- |
| Requests per minute    | 15                     |
| Requests per day       | 1,500                  |
| Reset time             | Midnight Pacific Time  |

The **delay slider** (default 4 s) adds a pause between questions to stay within the 15 RPM limit. Increase it to 5–6 s when running RAGAS mode with many questions.

---

## Tech Stack

- **[Streamlit](https://streamlit.io/)** — UI framework
- **[LangChain](https://langchain.com/)** — document loading, splitting, retrieval chain
- **[ChromaDB](https://www.trychroma.com/)** — local vector store
- **[HuggingFace sentence-transformers](https://sbert.net/)** — embedding models (run locally, no API key)
- **[Gemini 3.5 Flash Lite](https://ai.google.dev/)** — LLM for generation and self-evaluation
- **[RAGAS](https://docs.ragas.io/)** — independent RAG evaluation framework
- **[Plotly](https://plotly.com/)** — interactive charts

---

## License

MIT
