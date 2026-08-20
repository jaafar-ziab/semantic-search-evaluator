"""Sanity checks for evaluation/constants.py"""
from evaluation.constants import (
    CRITERION_ORDER,
    RAGAS_CRITERION_ORDER,
    UNABLE_TO_ANSWER_PHRASES,
)


class TestCriterionOrder:
    def test_non_empty(self):
        assert len(CRITERION_ORDER) > 0

    def test_all_strings(self):
        assert all(isinstance(c, str) for c in CRITERION_ORDER)

    def test_no_duplicates(self):
        assert len(CRITERION_ORDER) == len(set(CRITERION_ORDER))

    def test_contains_expected_criteria(self):
        expected = {"Relevancy", "Correctness", "Completeness", "Faithfulness",
                    "Clarity", "Conciseness", "Context Understanding"}
        assert expected == set(CRITERION_ORDER)

    def test_has_seven_criteria(self):
        assert len(CRITERION_ORDER) == 7


class TestRagasCriterionOrder:
    def test_non_empty(self):
        assert len(RAGAS_CRITERION_ORDER) > 0

    def test_all_strings(self):
        assert all(isinstance(c, str) for c in RAGAS_CRITERION_ORDER)

    def test_no_duplicates(self):
        assert len(RAGAS_CRITERION_ORDER) == len(set(RAGAS_CRITERION_ORDER))

    def test_contains_expected_metrics(self):
        expected = {"Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"}
        assert expected == set(RAGAS_CRITERION_ORDER)

    def test_has_four_metrics(self):
        assert len(RAGAS_CRITERION_ORDER) == 4


class TestUnableToAnswerPhrases:
    def test_non_empty(self):
        assert len(UNABLE_TO_ANSWER_PHRASES) > 0

    def test_all_lowercase(self):
        # Phrases must be lowercase because matching is done on answer.lower()
        assert all(p == p.lower() for p in UNABLE_TO_ANSWER_PHRASES)

    def test_all_strings(self):
        assert all(isinstance(p, str) for p in UNABLE_TO_ANSWER_PHRASES)

    def test_contains_key_phrase(self):
        assert "cannot answer this question" in UNABLE_TO_ANSWER_PHRASES
