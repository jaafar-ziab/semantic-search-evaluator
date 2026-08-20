"""RAGAS evaluation: wraps the ragas 0.2.x framework to produce 0-10 scores.

ragas 0.2.x uses lowercase module-level metric instances and LangchainLLMWrapper,
which works with any LangChain-compatible LLM (including Gemini).
"""
import math


def evaluate_with_ragas(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    llm,
    embeddings,
) -> dict[str, float]:
    """Run four core RAGAS metrics and return scores scaled to 0–10.

    All imports are lazy so the heavy ragas/datasets packages only load on the
    first RAGAS evaluation run, keeping app startup fast.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    dataset = Dataset.from_dict({
        "question":     [question],
        "answer":       [answer],
        "contexts":     [contexts],
        "ground_truth": [ground_truth],
    })

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        raise_exceptions=False,
    )

    def _scale(key: str) -> float:
        """Get a metric score from the result and scale it from [0,1] to [0,10]."""
        try:
            val = result[key]
        except (KeyError, TypeError):
            return 0.0
        if val is None:
            return 0.0
        try:
            f = float(val)
            return 0.0 if math.isnan(f) else round(f * 10, 2)
        except (TypeError, ValueError):
            return 0.0

    return {
        "Faithfulness":      _scale("faithfulness"),
        "Answer Relevancy":  _scale("answer_relevancy"),
        "Context Precision": _scale("context_precision"),
        "Context Recall":    _scale("context_recall"),
    }
