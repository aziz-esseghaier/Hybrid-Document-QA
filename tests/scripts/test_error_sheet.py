"""Tests for the review sheet of answer-model errors."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("error_sheet", ROOT / "scripts" / "error_sheet.py")
error_sheet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(error_sheet)


def test_numbers_ignore_separators_and_single_digits():
    assert error_sheet.numbers("12,5 % in 2023, then 12.5 and 1 234 units; 7 days") == {"125", "2023", "1234"}


def test_page_hints_find_reference_numbers_in_the_text_read():
    raw = {"r": "<table>2023: 45%</table>", "o": "<img src='x'> 12"}
    texts = {"r": "2023: 45%", "o": "12"}
    hints = error_sheet.page_hints(["45% in 2023, up from 12", "30%"], ["r"], ["o"], raw, texts)
    assert (hints["reference_numbers"], hints["in_relevant_text"], hints["in_other_text"]) == (4, 2, 1)
    assert hints["missing"] == ["30"]
    assert (hints["tables"], hints["images"]) == (1, 0)


def test_read_labels_checks_every_answer_once():
    text = "# comment\n1 I left out two items\n\n2 J\n"
    assert error_sheet.read_labels(text, [1, 2]) == {1: "I", 2: "J"}
    with pytest.raises(ValueError, match="Unlabeled"):
        error_sheet.read_labels(text, [1, 2, 3])
    with pytest.raises(ValueError, match="twice"):
        error_sheet.read_labels("1 I\n1 V\n", [1])
    with pytest.raises(ValueError, match="Bad label"):
        error_sheet.read_labels("1 Z\n", [1])


def test_count_keeps_every_code():
    counts = error_sheet.count([{"code": "I"}, {"code": "I"}, {"code": "R"}])
    assert counts["incomplete"] == 2 and counts["reference problem"] == 1 and counts["no answer"] == 0
    assert list(counts) == list(error_sheet.CODES.values())
