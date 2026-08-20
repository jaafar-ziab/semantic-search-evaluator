"""Tests for utils/naming.py"""
import pytest
from utils.naming import sanitize_name, overlap_for_chunk_size, collection_name_for


class TestSanitizeName:
    def test_safe_string_unchanged(self):
        assert sanitize_name("hello_world") == "hello_world"

    def test_spaces_replaced(self):
        assert sanitize_name("hello world") == "hello_world"

    def test_special_chars_replaced(self):
        assert sanitize_name("my/file:name") == "my_file_name"

    def test_dots_and_dashes_preserved(self):
        assert sanitize_name("file-name.txt") == "file-name.txt"

    def test_leading_trailing_underscores_stripped(self):
        assert sanitize_name("/leading") == "leading"

    def test_empty_string_returns_file(self):
        assert sanitize_name("") == "file"

    def test_all_special_chars_returns_file(self):
        assert sanitize_name("///") == "file"

    def test_alphanumeric_preserved(self):
        result = sanitize_name("Model123")
        assert result == "Model123"


class TestOverlapForChunkSize:
    def test_10_percent_of_300(self):
        assert overlap_for_chunk_size(300) == 30

    def test_10_percent_of_500(self):
        assert overlap_for_chunk_size(500) == 50

    def test_floor_is_20(self):
        # 10% of 150 = 15, floor kicks in
        assert overlap_for_chunk_size(150) == 20

    def test_floor_boundary(self):
        # 10% of 200 = 20, exactly at floor
        assert overlap_for_chunk_size(200) == 20

    def test_large_chunk(self):
        assert overlap_for_chunk_size(2000) == 200

    def test_returns_int(self):
        result = overlap_for_chunk_size(1000)
        assert isinstance(result, int)


class TestCollectionNameFor:
    def test_returns_string(self):
        name = collection_name_for("model", 500, 50, "cosine")
        assert isinstance(name, str)

    def test_starts_with_col_(self):
        name = collection_name_for("model", 500, 50, "cosine")
        assert name.startswith("col_")

    def test_max_63_chars(self):
        name = collection_name_for("sentence-transformers/all-mpnet-base-v2", 1500, 150, "cosine")
        assert len(name) <= 63

    def test_deterministic(self):
        a = collection_name_for("model", 500, 50, "cosine")
        b = collection_name_for("model", 500, 50, "cosine")
        assert a == b

    def test_different_params_give_different_names(self):
        a = collection_name_for("model", 500, 50, "cosine")
        b = collection_name_for("model", 500, 50, "l2")
        assert a != b

    def test_different_models_give_different_names(self):
        a = collection_name_for("model-a", 500, 50, "cosine")
        b = collection_name_for("model-b", 500, 50, "cosine")
        assert a != b
