"""Tests for the dev error analysis."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("analyze_errors", ROOT / "scripts" / "analyze_errors.py")
analyze_errors = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze_errors)

VISUAL = ["p1", "p2", "p3", "p4"]


def cause(label="incorrect", given=("p1",), found=True, cited=("p1",), relevant=("p1",), auto=False, candidates=3):
    record = {"given": list(given), "found": found, "cited": list(cited)}
    return analyze_errors.error_cause(record, {"label": label, "auto": auto}, set(relevant), VISUAL, candidates)


def test_first_rank():
    assert analyze_errors.first_rank(VISUAL, {"p3", "p4"}) == 3
    assert analyze_errors.first_rank(VISUAL, {"p9"}) is None


def test_each_cause():
    assert cause(label="correct") is None
    assert cause(auto=True, given=("p2",)) == "failed reply"
    assert cause(given=("p2",), relevant=("p3",)) == "ranking miss"
    assert cause(given=("p2",), relevant=("p4",)) == "visual miss"  # outside the reranker's top 3
    assert cause(found=False, cited=()) == "said not found"
    assert cause(given=("p1", "p2"), cited=("p2",)) == "wrong page"
    assert cause(label="partially correct") == "misread"


def test_summarize_counts_causes_and_coverage():
    rows = [
        {"label": "correct", "cause": None, "fused_rank": 1, "coverage": 1.0},
        {"label": "incorrect", "cause": "ranking miss", "fused_rank": 7, "coverage": 0.0},
        {"label": "partially correct", "cause": "misread", "fused_rank": 2, "coverage": 0.5},
        {"label": "incorrect", "cause": "visual miss", "fused_rank": None, "coverage": 0.0},
    ]
    summary = analyze_errors.summarize(rows)
    assert (summary["questions"], summary["not_correct"]) == (4, 3)
    assert summary["causes"]["misread"] == {"count": 1, "partially_correct": 1}
    assert summary["retrieval_share"] == round(2 / 3, 4)
    assert summary["ranking_miss_in_fused_top10"] == 1
    assert summary["coverage_when_read"] == {"correct": 1.0, "not_correct": 0.5}
