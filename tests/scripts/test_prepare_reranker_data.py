"""Tests for the reranker training data."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image

from doc_qa.ingest import vdr

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prepare_reranker_data", ROOT / "scripts" / "prepare_reranker_data.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def doc(n: int) -> str:
    return f"{n:040d}"


def page(n: int, d: int) -> str:
    return f"fr_{n}_{doc(d)}"


def question(n: int, d: int, negatives: list[str]) -> dict:
    return {"id": page(n, d), "query": f"q{n}", "negatives": negatives}


# Documents 1-6 hold one or two questions; their wrong pages come from documents 7-9 and from each other.
QUESTIONS = [
    question(0, 1, [page(0, 7), page(1, 7), page(0, 8)]),
    question(1, 1, [page(0, 8), page(1, 8), page(0, 9)]),
    question(0, 2, [page(0, 1), page(0, 7), page(0, 9)]),
    question(0, 3, [page(1, 7), page(0, 8), page(1, 9)]),
    question(0, 4, [page(0, 9), page(1, 9), page(0, 7)]),
    question(0, 5, [page(0, 3), page(1, 8), page(1, 9)]),
    question(0, 6, None),
]
ALL_PAGES = {q["id"] for q in QUESTIONS} | {page(n, d) for n in (0, 1) for d in (7, 8, 9)}


def test_one_question_per_document_and_no_document_in_both_splits():
    sample = prep.sample_questions(QUESTIONS, ALL_PAGES, {"validation": 1, "train": 3}, {"validation": 2, "train": 1}, 0)
    assert [q["split"] for q in sample] == ["validation", "train", "train", "train"]
    documents = [vdr.document_of(q["positive"]) for q in sample]
    assert len(set(documents)) == len(documents)
    pages = {split: {p for q in sample if q["split"] == split for p in [q["positive"], *q["negatives"]]}
             for split in ("validation", "train")}
    assert not {vdr.document_of(p) for p in pages["validation"]} & {vdr.document_of(p) for p in pages["train"]}
    assert sample == prep.sample_questions(
        QUESTIONS, ALL_PAGES, {"validation": 1, "train": 3}, {"validation": 2, "train": 1}, 0
    )


def test_validation_questions_may_share_documents():
    sample = prep.sample_questions(QUESTIONS, ALL_PAGES, {"validation": 10, "train": 0}, {"validation": 1, "train": 1}, 0)
    # Document 2's wrong page is in document 1, and document 5's in document 3; all are kept. 6 has no wrong pages.
    assert sorted(vdr.document_of(q["positive"]) for q in sample) == [doc(d) for d in range(1, 6)]


def test_unusable_pages_are_skipped_and_the_order_kept():
    usable = ALL_PAGES - {page(0, 7), page(0, 3)}
    sample = prep.sample_questions(QUESTIONS, usable, {"validation": 0, "train": 10}, {"validation": 1, "train": 2}, 0)
    by_id = {q["query_id"]: q for q in sample}
    assert page(0, 3) not in by_id and page(0, 6) not in by_id  # unusable right page; no wrong pages
    assert by_id[page(0, 4)]["negatives"] == [page(0, 9), page(1, 9)]
    assert by_id[page(0, 2)]["negatives"] == [page(0, 1), page(0, 9)]  # page 0 of document 7 skipped
    assert by_id[page(0, 5)]["negatives"] == [page(1, 8), page(1, 9)]


def test_right_pages_without_text_or_too_long_are_dropped():
    sample = [{"split": "train", "query": "q", "positive": p, "negatives": []} for p in ("a", "b", "c")]
    texts = {"a": "  short  ", "b": "x" * 50, "c": "x" * 500}
    kept, dropped = prep.keep_readable(sample, texts, lambda q, t: len(t), {"min_chars": 20, "max_tokens": 100})
    assert [q["positive"] for q in kept] == ["b"]
    assert dropped == {("train", "right page without text"): 1, ("train", "right page cut"): 1}


class CharTokenizer:
    """One token per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buffer, "JPEG")
    return buffer.getvalue()


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the script on fake VDR files; returns a function () -> (data folder, summary)."""
    rows = QUESTIONS + [{"id": p, "query": None, "negatives": None} for p in sorted(ALL_PAGES - {q["id"] for q in QUESTIONS})]
    remote = {"fr/train-00000-of-00002.parquet": rows[:4], "fr/train-00001-of-00002.parquet": rows[4:]}
    downloads = []

    def hf_hub_download(repo, name, repo_type, revision, local_dir):
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(remote[name], pa.schema([("id", pa.string()), ("query", pa.string()),
                                                              ("negatives", pa.list_(pa.string()))]))
        table = table.append_column("image", pa.array([{"bytes": jpeg(), "path": None}] * len(table)))
        pq.write_table(table, path)
        downloads.append(name)
        return str(path)

    overlap = tmp_path / "overlap"
    overlap.mkdir()
    (overlap / "config.yaml").write_text(yaml.safe_dump(
        {"training": {"repo": "x/vdr", "revision": "r", "languages": ["fr"]}}), encoding="utf-8")
    (overlap / "excluded_documents.csv").write_text(f"document,pages\n{doc(4)},1\n", encoding="utf-8")
    (overlap / "unreadable_pages.csv").write_text(f"page_id,language\n{page(1, 9)},fr\n", encoding="utf-8")
    train_cfg = yaml.safe_load((ROOT / "configs" / "train_reranker.yaml").read_text(encoding="utf-8"))
    train_cfg.update(train_negatives=1, validation_negatives=2, max_tokens=2000)  # characters: the template is ~400
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs" / "reranker_data.yaml").read_text(encoding="utf-8"))
    cfg.update(overlap=str(overlap), training_config=str(tmp_path / "train.yaml"), train_questions=3,
               validation_questions=1)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    monkeypatch.setattr(prep, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(vdr, "list_repo_files", lambda *args, **kwargs: [*remote, "en/train-00000-of-00001.parquet"])
    monkeypatch.setattr(prep, "load_tokenizer", lambda train_cfg: CharTokenizer())

    def start():
        monkeypatch.setattr(sys, "argv", ["prepare", "--config", str(tmp_path / "config.yaml")])
        prep.main()
        summary = json.loads((tmp_path / "results" / "reranker_data" / "summary.json").read_text(encoding="utf-8"))
        return tmp_path / "data" / train_cfg["data"], summary

    start.remote = remote
    start.downloads = downloads
    start.ocr = tmp_path / "data" / "derived" / "ocr" / cfg["ocr_dataset"]
    return start


def test_images_first_then_the_training_files_once_every_page_has_text(run):
    out, summary = run()
    assert summary["vdr_questions"] == {"fr": 6}  # document 4 is excluded
    # How many training questions remain depends on the documents validation draws.
    n_train = summary["sampled"]["train"]["fr"]
    assert summary["sampled"]["validation"] == {"fr": 1} and 1 <= n_train <= 3
    images = sorted(p.stem for p in (out / "images").iterdir())
    assert len(images) == summary["pages"] and summary["pages_with_text"] == 0
    assert page(1, 9) not in images and not any(p.endswith(doc(4)) for p in images)
    assert not (out / "train.jsonl").exists()
    # Every file is read once for the questions, then again if it holds a page to OCR.
    with_images = sum(any(r["id"] in images for r in rows) for rows in run.remote.values())
    assert len(run.downloads) == 2 + with_images

    run.ocr.mkdir(parents=True)
    with (run.ocr / "shard0.jsonl").open("w", encoding="utf-8") as f:
        for page_id in images:
            f.write(json.dumps({"page_id": page_id, "text": f"text of {page_id}", "seconds": 1}) + "\n")
    out, summary = run()
    assert len(run.downloads) == 2 + with_images  # questions cached, images no longer needed
    train = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    validation = [json.loads(line) for line in (out / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    assert (len(train), len(validation)) == (n_train, 1)
    assert set(train[0]) == {"query_id", "language", "query", "positive", "negatives"}
    pages = [json.loads(line) for line in (out / "pages.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {p["page_id"] for p in pages} == set(images)
    assert summary["kept"] == summary["sampled"] and summary["dropped"] == {"validation": {}, "train": {}}
