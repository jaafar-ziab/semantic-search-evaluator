"""Tests for utils/history.py"""
import pytest
import pandas as pd
from pathlib import Path


@pytest.fixture()
def tmp_results_dir(tmp_path, monkeypatch):
    """Redirect RESULTS_DIR to a temporary directory for each test."""
    import utils.history as history_module
    import config as config_module

    monkeypatch.setattr(config_module, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(history_module, "RESULTS_DIR", tmp_path)
    return tmp_path


class TestSaveRun:
    def test_creates_csv_file(self, tmp_results_dir):
        from utils.history import save_run

        evals = [{"Criterion": "Relevancy", "Average Score": 8.0, "Chunk Size": 500}]
        path = save_run(evals, "Chunk Size", "self-scoring")

        assert path.exists()
        assert path.suffix == ".csv"

    def test_csv_contains_correct_data(self, tmp_results_dir):
        from utils.history import save_run

        evals = [{"Criterion": "Faithfulness", "Average Score": 7.5, "Chunk Size": 800}]
        path = save_run(evals, "Chunk Size", "ragas")

        df = pd.read_csv(path)
        assert "Criterion" in df.columns
        assert df.iloc[0]["Criterion"] == "Faithfulness"

    def test_filename_contains_mode_and_method(self, tmp_results_dir):
        from utils.history import save_run

        path = save_run([], "Similarity Metric", "RAGAS")
        assert "similarity_metric" in path.name
        assert "ragas" in path.name

    def test_creates_results_dir_if_missing(self, tmp_path, monkeypatch):
        import utils.history as history_module
        import config as config_module

        nested = tmp_path / "new_dir" / "results"
        monkeypatch.setattr(config_module, "RESULTS_DIR", nested)
        monkeypatch.setattr(history_module, "RESULTS_DIR", nested)

        from utils.history import save_run
        save_run([], "Chunk Size", "self-scoring")
        assert nested.exists()

    def test_returns_path_object(self, tmp_results_dir):
        from utils.history import save_run

        result = save_run([], "Embedding Model", "self-scoring")
        assert isinstance(result, Path)


class TestLoadRunHistory:
    def test_empty_directory_returns_empty_list(self, tmp_results_dir):
        from utils.history import load_run_history

        assert load_run_history() == []

    def test_missing_directory_returns_empty_list(self, tmp_path, monkeypatch):
        import utils.history as history_module
        import config as config_module

        nonexistent = tmp_path / "does_not_exist"
        monkeypatch.setattr(config_module, "RESULTS_DIR", nonexistent)
        monkeypatch.setattr(history_module, "RESULTS_DIR", nonexistent)

        from utils.history import load_run_history
        assert load_run_history() == []

    def test_saved_run_appears_in_history(self, tmp_results_dir):
        from utils.history import save_run, load_run_history

        save_run([{"Criterion": "Relevancy", "Average Score": 5.0, "Chunk Size": 300}],
                 "Chunk Size", "self-scoring")
        history = load_run_history()
        assert len(history) == 1

    def test_history_entry_has_required_keys(self, tmp_results_dir):
        from utils.history import save_run, load_run_history

        save_run([], "Similarity Metric", "ragas")
        entry = load_run_history()[0]
        assert "file" in entry
        assert "timestamp" in entry
        assert "mode" in entry
        assert "eval" in entry

    def test_multiple_runs_newest_first(self, tmp_results_dir):
        from utils.history import save_run, load_run_history
        import time

        save_run([], "Chunk Size", "self-scoring")
        time.sleep(1.1)  # ensure different timestamps
        save_run([], "Embedding Model", "ragas")

        history = load_run_history()
        assert len(history) == 2
        # Newest first — second run's file name sorts higher alphabetically
        assert history[0]["file"].name > history[1]["file"].name
