"""Tests for evaluation/self_scorer.py"""
import pytest
from evaluation.self_scorer import parse_combined_response, aggregate_scores


class TestParseCombinedResponse:
    def test_normal_response_splits_correctly(self):
        content = "The answer is 42.\n---EVALUATION---\nRelevancy: 8\nCorrectness: 7"
        answer, scores = parse_combined_response(content)
        assert answer == "The answer is 42."
        assert scores["Relevancy"] == 8.0
        assert scores["Correctness"] == 7.0

    def test_missing_separator_returns_empty_scores(self):
        content = "Just an answer without separator."
        answer, scores = parse_combined_response(content)
        assert answer == "Just an answer without separator."
        assert scores == {}

    def test_unable_to_answer_sets_all_scores_to_zero(self):
        content = (
            "I cannot answer this question based on the context.\n"
            "---EVALUATION---\n"
            "Relevancy: 8\nCorrectness: 9"
        )
        answer, scores = parse_combined_response(content)
        assert scores["Relevancy"] == 0.0
        assert scores["Correctness"] == 0.0

    def test_missing_information_phrase_zeroes_scores(self):
        content = "Missing information in the document.\n---EVALUATION---\nRelevancy: 7"
        _, scores = parse_combined_response(content)
        assert scores["Relevancy"] == 0.0

    def test_float_score_rounded(self):
        content = "Answer.\n---EVALUATION---\nRelevancy: 7.6"
        _, scores = parse_combined_response(content)
        assert scores["Relevancy"] == 8.0

    def test_malformed_score_line_skipped(self):
        content = "Answer.\n---EVALUATION---\nRelevancy: not_a_number\nCorrectness: 5"
        _, scores = parse_combined_response(content)
        assert "Relevancy" not in scores
        assert scores["Correctness"] == 5.0

    def test_lines_without_colon_skipped(self):
        content = "Answer.\n---EVALUATION---\nsome random line\nClarity: 6"
        _, scores = parse_combined_response(content)
        assert list(scores.keys()) == ["Clarity"]

    def test_scores_are_numeric(self):
        content = "Answer.\n---EVALUATION---\nRelevancy: 9"
        _, scores = parse_combined_response(content)
        assert isinstance(scores["Relevancy"], (int, float))

    def test_answer_is_stripped(self):
        content = "  Padded answer.  \n---EVALUATION---\nRelevancy: 5"
        answer, _ = parse_combined_response(content)
        assert answer == "Padded answer."

    def test_multiple_colons_in_score_line(self):
        # Only the first colon should split criterion from value
        content = "Answer.\n---EVALUATION---\nRelevancy: 8: extra"
        _, scores = parse_combined_response(content)
        # "8: extra" is not a valid float, so the line should be skipped
        assert "Relevancy" not in scores


class TestAggregateScores:
    def test_single_record_averages_equal_values(self):
        evals = [{"scores": {"Relevancy": 8.0, "Correctness": 6.0}}]
        avgs, stds = aggregate_scores(evals)
        assert avgs["Relevancy"] == 8.0
        assert avgs["Correctness"] == 6.0

    def test_multiple_records_averaged(self):
        evals = [
            {"scores": {"Relevancy": 6.0}},
            {"scores": {"Relevancy": 8.0}},
        ]
        avgs, stds = aggregate_scores(evals)
        assert avgs["Relevancy"] == 7.0

    def test_std_dev_zero_for_identical_scores(self):
        evals = [
            {"scores": {"Relevancy": 7.0}},
            {"scores": {"Relevancy": 7.0}},
        ]
        _, stds = aggregate_scores(evals)
        assert stds["Relevancy"] == 0.0

    def test_std_dev_nonzero_for_varying_scores(self):
        evals = [
            {"scores": {"Relevancy": 4.0}},
            {"scores": {"Relevancy": 10.0}},
        ]
        _, stds = aggregate_scores(evals)
        assert stds["Relevancy"] > 0

    def test_missing_scores_key_ignored(self):
        evals = [{"question": "q"}, {"scores": {"Relevancy": 5.0}}]
        avgs, _ = aggregate_scores(evals)
        assert avgs["Relevancy"] == 5.0

    def test_empty_evaluations_returns_empty_dicts(self):
        avgs, stds = aggregate_scores([])
        assert avgs == {}
        assert stds == {}

    def test_returns_two_dicts(self):
        result = aggregate_scores([{"scores": {"A": 5.0}}])
        assert len(result) == 2
