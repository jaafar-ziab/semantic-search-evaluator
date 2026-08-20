"""Evaluation criteria names and phrase lists shared across scoring modules."""

CRITERION_ORDER = [
    "Relevancy",
    "Correctness",
    "Completeness",
    "Faithfulness",
    "Clarity",
    "Conciseness",
    "Context Understanding",
]

RAGAS_CRITERION_ORDER = [
    "Faithfulness",
    "Answer Relevancy",
    "Context Precision",
    "Context Recall",
]

# Phrases that indicate the LLM could not answer — all scores become 0.
UNABLE_TO_ANSWER_PHRASES = (
    "i cannot answer this question",
    "cannot answer this question",
    "missing information",
    "insufficient information",
    "no relevant information",
)
