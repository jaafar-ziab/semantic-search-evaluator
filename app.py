"""RAG Evaluation Dashboard — main Streamlit entry point.

Responsibilities:
  - Page configuration and session-state initialisation
  - Question editor (editable before each run)
  - Multi-document PDF upload
  - Run button → delegates to pipeline.run_evaluation
  - Results rendering + run-history panel
"""
import json

import pandas as pd
import streamlit as st

from config import GEMINI_API_KEY, QUESTIONS_FILE
from evaluation.constants import CRITERION_ORDER
from pipeline import run_evaluation
from ui.results import render_results
from ui.sidebar import render_sidebar
from utils.history import load_run_history, save_run
from utils.pdf_loader import load_pdf

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Evaluation Dashboard",
    page_icon="🔍",
    layout="wide",
)
st.title("🔍 RAG Evaluation Dashboard")
st.caption(
    "Compare how similarity metric, chunk size, or embedding model affects "
    "retrieval quality — scored by self-evaluation or independent RAGAS metrics."
)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------

defaults = {
    "all_evaluations":   [],
    "final_evaluations": [],
    "group_col":         None,
    "eval_method":       "Self-scoring",
    "criterion_order":   CRITERION_ORDER,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ---------------------------------------------------------------------------
# Sidebar — returns a config dict with all pipeline settings
# ---------------------------------------------------------------------------

cfg = render_sidebar()

# ---------------------------------------------------------------------------
# Question editor — loaded from eval_questions.json, editable before each run
# ---------------------------------------------------------------------------

with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
    stored = json.load(f)

with st.expander("📝 Evaluation Questions (click to edit)", expanded=False):
    st.caption(
        "Edit, add or remove rows below. Changes apply to the next run only — "
        "click **Save to file** to make them permanent."
    )
    edited_df = st.data_editor(
        pd.DataFrame(stored["questions"])[["id", "question", "answer"]],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "id":       st.column_config.NumberColumn("ID", width="small"),
            "question": st.column_config.TextColumn("Question", width="large"),
            "answer":   st.column_config.TextColumn("Ground Truth Answer", width="large"),
        },
    )

    if st.button("💾 Save to file", help="Permanently update eval_questions.json"):
        stored["questions"] = edited_df.to_dict(orient="records")
        with open(QUESTIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(stored, f, indent=2, ensure_ascii=False)
        st.success("Questions saved.")

questions = edited_df.dropna(subset=["question", "answer"]).to_dict(orient="records")

# ---------------------------------------------------------------------------
# Multi-document PDF upload
# ---------------------------------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
)

docs = []
if uploaded_files:
    for uf in uploaded_files:
        with st.spinner(f"Reading {uf.name}…"):
            docs.extend(load_pdf(uf.getvalue(), uf.name))
    st.success(
        f"Loaded **{len(docs)}** page(s) from "
        f"{len(uploaded_files)} file(s): "
        + ", ".join(f"`{u.name}`" for u in uploaded_files)
    )

# ---------------------------------------------------------------------------
# Run button
# ---------------------------------------------------------------------------

can_run = bool(docs) and bool(cfg["varying_values"]) and bool(questions)

if not docs:
    st.info("Upload at least one PDF to continue.")
elif not cfg["varying_values"]:
    st.info("Select at least one value to compare in the sidebar.")
elif not questions:
    st.warning("Add at least one question in the editor above.")

if st.button("▶ Run Evaluation", type="primary", disabled=not can_run):
    if not GEMINI_API_KEY:
        st.error("API_KEY is not set. Create a `.env` file with `API_KEY=<your key>`.")
    else:
        run_evaluation(
            docs=docs,
            questions=questions,
            mode=cfg["mode"],
            varying_values=cfg["varying_values"],
            fixed=cfg["fixed"],
            search_k=cfg["search_k"],
            streaming=cfg["streaming"],
            delay_seconds=cfg["delay_seconds"],
            eval_method=cfg["eval_method"],
            use_reranking=cfg["use_reranking"],
            retrieval_pool=cfg["retrieval_pool"],
        )
        if st.session_state.final_evaluations:
            path = save_run(
                st.session_state.final_evaluations,
                st.session_state.group_col,
                st.session_state.eval_method,
            )
            st.toast(f"Run saved → {path.name}", icon="✅")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

if st.session_state.final_evaluations:
    st.divider()
    render_results(
        st.session_state.final_evaluations,
        st.session_state.group_col,
        st.session_state.criterion_order,
        st.session_state.eval_method,
    )

# ---------------------------------------------------------------------------
# Run history panel
# ---------------------------------------------------------------------------

history = load_run_history()
if history:
    st.divider()
    with st.expander(f"📂 Run History ({len(history)} saved runs)", expanded=False):
        for run in history:
            col_info, col_dl = st.columns([4, 1])
            with col_info:
                st.markdown(
                    f"**{run['timestamp']}** · {run['mode']} · {run['eval']}"
                )
            with col_dl:
                csv_bytes = run["file"].read_bytes()
                st.download_button(
                    "⬇ CSV",
                    csv_bytes,
                    run["file"].name,
                    "text/csv",
                    key=run["file"].name,
                )
