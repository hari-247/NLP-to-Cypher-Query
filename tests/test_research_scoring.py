import pytest

from research.score_execution import compare


def test_unordered_match_preserves_duplicate_rows():
    refs = {"one": {"expected_rows": [[1], [2], [1]], "kind": "list"}}
    assert compare(refs, {"one": {"rows": [[2], [1], [1]]}})["correct"] == 1
    assert compare(refs, {"one": {"rows": [[1], [2]]}})["wrong_rows"] == 1


def test_counts_order_missing_error_and_empty_separately():
    refs = {"ordered": {"expected_rows": [[1], [2]], "ordered": True},
            "error": {"expected_rows": [[7]]}, "missing": {"expected_rows": [[1]]},
            "empty": {"expected_rows": []}}
    observed = {"ordered": {"rows": [[2], [1]]}, "error": {"status": "execution_error"},
                "empty": {"rows": []}}
    result = compare(refs, observed)
    assert result["cases"] == 4
    assert result["execution_error"] == result["missing"] == result["wrong_rows"] == result["correct"] == 1
    assert result["informative_cases"] == 3
    assert result["empty_or_null_cases"] == 1


def test_unknown_ids_are_rejected():
    with pytest.raises(ValueError, match="unexpected prediction"):
        compare({"reference": {"expected_rows": []}}, {"different": {"rows": []}})
