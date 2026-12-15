"""Tests for the reranker training data and metrics."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("train_reranker", ROOT / "scripts" / "train_reranker.py")
train_reranker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_reranker)


class CharTokenizer:
    """One token per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_questions_put_the_right_page_first(tmp_path):
    write(tmp_path / "pages.jsonl", [{"page_id": p, "text": f"text of {p}"} for p in "abcd"])
    write(tmp_path / "train.jsonl", [
        {"query_id": "1", "language": "fr", "query": "Q1", "positive": "c", "negatives": ["a", "b", "d"]},
        {"query_id": "2", "language": "en", "query": "Q2", "positive": "a", "negatives": ["b"]},  # too few negatives
    ])
    cfg = {"instruction": "Judge.", "max_tokens": 1000}
    questions = train_reranker.load_questions(tmp_path, "train", 2, CharTokenizer(), cfg)
    assert [q["language"] for q in questions] == ["fr"]
    prompts = ["".join(map(chr, p)) for p in questions[0]["prompts"]]
    assert ["text of c" in prompts[0], "text of a" in prompts[1], "text of b" in prompts[2]] == [True] * 3
    assert len(prompts) == 3 and all("<Query>: Q1" in p for p in prompts)
    with pytest.raises(SystemExit, match="No validation questions"):
        train_reranker.load_questions(tmp_path, "validation", 2, CharTokenizer(), cfg)


def test_metrics_per_language_count_ties_against_the_right_page():
    scores = np.array([[3.0, 1.0, 2.0], [1.0, 2.0, 0.0], [1.0, 1.0, 0.0]])  # ranks 1, 2 and 2 (tie)
    metrics = train_reranker.ranking_metrics(scores, ["fr", "en", "fr"])
    assert metrics == {
        "mrr": 0.6667, "top1": 0.3333, "mrr_en": 0.5, "top1_en": 0.0, "mrr_fr": 0.75, "top1_fr": 0.5,
    }


def test_training_uses_the_pipeline_model_and_prompt():
    load = lambda name: yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
    train, pipeline = load("train_reranker.yaml"), load("rerank_tomoro_top20.yaml")
    for key in ("model", "revision", "dtype", "instruction"):
        assert train[key] == pipeline[key]
