"""Evaluation pipeline: LLM setup, answer generation, and the main evaluation loop."""
import json
import time

import streamlit as st

from config import GEMINI_API_KEY
from evaluation import (
    ANSWER_ONLY_SYSTEM_PROMPT,
    COMBINED_SYSTEM_PROMPT,
    CRITERION_ORDER,
    RAGAS_CRITERION_ORDER,
    aggregate_scores,
    evaluate_with_ragas,
    parse_combined_response,
)
from rag.indexer import get_embedding_model, index_document
from rag.retriever import rerank_docs, resolve_params


@st.cache_resource(show_spinner=False)
def get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GEMINI_API_KEY,
        temperature=0,
    )


def _chunk_text(chunk) -> str:
    """Extract plain text from a streaming chunk whose content may be a list."""
    c = chunk.content
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c)


def _generate_answer(llm, messages: list, streaming: bool) -> str:
    """Stream or invoke the LLM and return the full response string."""
    if streaming:
        placeholder = st.empty()
        content = ""
        for chunk in llm.stream(messages):
            content += _chunk_text(chunk)
            placeholder.markdown(content)
        return content
    with st.spinner("Generating answer..."):
        return llm.invoke(messages).content


def ask_and_evaluate(
    llm,
    question: str,
    ground_truth: str,
    retrieved_docs,
    streaming: bool,
    eval_method: str,
    embedding_model=None,
) -> tuple[str, dict]:
    """Generate an answer for `question` and evaluate it.

    Returns (answer_text, scores_dict).
    """
    context = "\n\n".join(d.page_content for d in retrieved_docs)

    if eval_method == "RAGAS":
        human_prompt = f"Question: {question}\n\nRetrieved Documents:\n{context}"
        messages = [("system", ANSWER_ONLY_SYSTEM_PROMPT), ("human", human_prompt)]
        answer = _generate_answer(llm, messages, streaming)
        st.markdown(f"**Answer:** {answer}")

        with st.spinner("Running RAGAS evaluation..."):
            contexts = [d.page_content for d in retrieved_docs]
            scores = evaluate_with_ragas(
                question, answer, contexts, ground_truth, llm, embedding_model
            )
        return answer, scores

    # Self-scoring mode
    human_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved Documents:\n{context}\n\n"
        f"Ground Truth Answer (for evaluation only): {ground_truth}\n\n"
        "Provide your answer followed by the evaluation exactly as specified."
    )
    messages = [("system", COMBINED_SYSTEM_PROMPT), ("human", human_prompt)]
    content = _generate_answer(llm, messages, streaming)
    answer, scores = parse_combined_response(content)
    st.markdown(f"**Answer:** {answer or content}")
    return answer, scores


def run_evaluation(
    docs,
    questions: list[dict],
    mode: str,
    varying_values: list,
    fixed: dict,
    search_k: int,
    streaming: bool,
    delay_seconds: int,
    eval_method: str,
    use_reranking: bool,
    retrieval_pool: int,
) -> None:
    """Run the full evaluation loop and populate st.session_state with results."""
    llm = get_llm()

    group_col = mode
    st.session_state.all_evaluations   = []
    st.session_state.final_evaluations = []
    st.session_state.group_col         = group_col
    st.session_state.eval_method       = eval_method
    st.session_state.criterion_order   = (
        RAGAS_CRITERION_ORDER if eval_method == "RAGAS" else CRITERION_ORDER
    )

    progress = st.progress(0.0)

    for step, value in enumerate(varying_values, start=1):
        model_name, chunk_size, chunk_overlap, similarity_metric = resolve_params(
            mode, value, fixed
        )

        st.subheader(f"{group_col}: {value}")
        with st.spinner(f"Indexing document ({group_col.lower()} = {value})..."):
            vector_store, n_chunks = index_document(
                docs, model_name, chunk_size, chunk_overlap, similarity_metric
            )

        fetch_k     = retrieval_pool if use_reranking else search_k
        rerank_note = f" → re-ranked to top {search_k}" if use_reranking else ""
        st.caption(
            f"**{n_chunks}** chunks · model: `{model_name}` · "
            f"chunk: {chunk_size} · overlap: {chunk_overlap} · "
            f"metric: `{similarity_metric}` · fetch k={fetch_k}{rerank_note} · "
            f"eval: {eval_method}"
        )

        retriever      = vector_store.as_retriever(search_kwargs={"k": fetch_k})
        embedding_model = get_embedding_model(model_name) if eval_method == "RAGAS" else None
        run_evaluations: list[dict] = []

        for i, item in enumerate(questions, start=1):
            question     = item["question"]
            ground_truth = item["answer"]
            retrieved    = retriever.invoke(question)

            if use_reranking:
                retrieved = rerank_docs(retrieved, question, search_k)

            with st.expander(f"Q{i}: {question}", expanded=False):
                st.write("**Retrieved context:**")
                for d in retrieved:
                    preview = d.page_content[:300] + ("..." if len(d.page_content) > 300 else "")
                    st.caption(preview)

                answer, scores = ask_and_evaluate(
                    llm, question, ground_truth, retrieved,
                    streaming, eval_method, embedding_model,
                )

                if scores:
                    st.write("**Scores:**")
                    st.json(scores)
                    run_evaluations.append({
                        "question_num":    i,
                        "question":        question,
                        "generated_answer":answer,
                        "ground_truth":    ground_truth,
                        "scores":          scores,
                    })
                else:
                    st.error(f"Could not parse evaluation scores for question {i}.")

            if delay_seconds:
                time.sleep(delay_seconds)

        st.session_state.all_evaluations.extend(run_evaluations)
        averages, stds = aggregate_scores(run_evaluations)
        for criterion, score in averages.items():
            st.session_state.final_evaluations.append({
                "Criterion":          criterion,
                group_col:            str(value),
                "Average Score":      score,
                "Standard Deviation": stds.get(criterion, 0.0),
            })

        progress.progress(step / len(varying_values))
