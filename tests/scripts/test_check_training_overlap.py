"""Tests for the training overlap check."""

import csv
import importlib.util
import io
import json
import random
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image, ImageDraw

from doc_qa.ingest import vdr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_training_overlap.py"
spec = importlib.util.spec_from_file_location("check_training_overlap", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

DOC_A, DOC_B, DOC_C = "a" * 40, "b" * 40, "c" * 40


def page(seed: int, width: int = 600, margin: int = 0) -> bytes:
    """Page of random blocks; another width or margin is another rendering of the same page."""
    rng = random.Random(seed)
    image = Image.new("RGB", (600, 800), "white")
    draw = ImageDraw.Draw(image)
    for row in range(20):
        for col in range(12):
            if rng.random() < 0.5:
                draw.rectangle([40 + col * 43, 40 + row * 36, 75 + col * 43, 60 + row * 36], fill="black")
    framed = Image.new("RGB", (600 + 2 * margin, 800 + 2 * margin), "white")
    framed.paste(image, (margin, margin))
    buffer = io.BytesIO()
    framed.resize((width, round(width * framed.height / framed.width))).save(buffer, "JPEG", quality=80)
    return buffer.getvalue()


def blank() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (600, 800), "white").save(buffer, "PNG")
    return buffer.getvalue()


def images(data: list[bytes]) -> pa.Array:
    return pa.array([{"bytes": d, "path": None} for d in data], pa.struct([("bytes", pa.binary()), ("path", pa.string())]))


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the script on small fake datasets; returns a function (extra arguments) -> results folder."""
    # Two single-table datasets: dev pages 1, 2 and a blank; test pages 3 and 4.
    for key, data in (("dev_set", [page(1), page(2), blank()]), ("test_set", [page(3), page(4)])):
        folder = tmp_path / "data" / "raw" / key / "data"
        folder.mkdir(parents=True)
        names = [f"{key}.pdf/page_{i}.jpg" for i in range(len(data))]
        pq.write_table(pa.table({"image_filename": names, "query": ["q"] * len(data), "answer": ["a"] * len(data),
                                 "image": images(data)}), folder / "test-00000-of-00001.parquet")
    datasets = {"datasets": {
        key: {"repo": f"x/{key}", "revision": "r", "role": role, "format": "v1_qa", "language": "fr"}
        for key, role in (("dev_set", "dev"), ("test_set", "test"))
    }}
    (tmp_path / "datasets.yaml").write_text(yaml.safe_dump(datasets), encoding="utf-8")

    # VDR: document A holds test page 3 (another size and margin), B holds nothing, C holds dev page 1.
    remote = {
        "fr/train-00000-of-00002.parquet": ([f"fr_0_{DOC_A}", f"fr_7_{DOC_A}", f"fr_2_{DOC_B}"], ["q1", "q2", "q3"],
                                            [page(10), page(3, 450, 25), page(11)]),
        "fr/train-00001-of-00002.parquet": ([f"fr_5_{DOC_B}"], [None], [blank()]),
        "en/train-00000-of-00001.parquet": ([f"en_1_{DOC_C}"], ["q4"], [page(1, 900)]),
    }
    downloads = []

    def hf_hub_download(repo, name, repo_type, revision, local_dir):
        ids, queries, data = remote[name]
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"id": ids, "query": queries, "image": images(data)}), path)
        downloads.append(name)
        return str(path)

    cfg = yaml.safe_load((SCRIPT.parents[1] / "configs" / "training_overlap.yaml").read_text(encoding="utf-8"))
    cfg.update(datasets_config=str(tmp_path / "datasets.yaml"), workers=1)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    monkeypatch.setattr(check, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(vdr, "list_repo_files", lambda *args, **kwargs: [*remote, "de/train-00000-of-00001.parquet", "README.md"])

    def start(*extra):
        monkeypatch.setattr(sys, "argv", ["check", "--config", str(tmp_path / "config.yaml"), *extra])
        check.main()
        return tmp_path / "results" / "training_overlap"

    start.remote = remote
    start.downloads = downloads
    start.raw = tmp_path / "data" / "raw" / "vdr"
    return start


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_matching_documents_are_excluded_whole(run):
    out = run()
    excluded = {r["document"]: r for r in read_csv(out / "excluded_documents.csv")}
    assert set(excluded) == {DOC_A, DOC_C}
    assert (excluded[DOC_A]["pages"], excluded[DOC_A]["matched_pages"]) == ("2", "1")
    assert excluded[DOC_A]["benchmark_documents"] == "test_set/test_set.pdf"
    assert [(r["training_page"], r["benchmark_page"]) for r in read_csv(out / "matches.csv")] == [
        (f"en_1_{DOC_C}", "dev_set/dev_set.pdf/page_0"), (f"fr_7_{DOC_A}", "test_set/test_set.pdf/page_0"),
    ]

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["files_compared"] == {"fr": "2/2", "en": "1/1"}
    assert summary["training"]["fr"] == {
        "pages": 4, "blank_pages": 1, "unreadable_pages": 0, "documents": 2, "queries": 3, "matched_pages": 1, "near_miss_pages": 0,
        "excluded_documents": 1, "excluded_pages": 2, "excluded_queries": 2,
    }
    dev = summary["benchmarks"]["dev_set"]
    assert (dev["pages"], dev["blank_pages"], dev["pages_in_training"]) == (3, 1, 1)
    assert dev["queries_with_relevant_page_in_training"] == 1
    assert summary["dev_vs_test"] == {"matched_dev_pages": 0, "near_miss_dev_pages": 0}
    assert len(list((out / "artifacts" / "training_confirmed").glob("*.jpg"))) == 2
    assert not list(run.raw.rglob("*.parquet"))  # each file is deleted once compared


def test_unreadable_training_images_are_skipped_and_listed(run, monkeypatch):
    monkeypatch.setattr(check, "MAX_UNREADABLE_SHARE", 0.5)
    run.remote["fr/train-00000-of-00002.parquet"][2][0] = b"not an image"  # fr_0 of document A
    out = run()
    assert read_csv(out / "unreadable_pages.csv") == [
        {"page_id": f"fr_0_{DOC_A}", "language": "fr", "bytes": "12", "first_bytes": b"not an image".hex()}
    ]
    french = json.loads((out / "summary.json").read_text(encoding="utf-8"))["training"]["fr"]
    assert (french["pages"], french["unreadable_pages"], french["blank_pages"], french["matched_pages"]) == (4, 1, 1, 1)


def test_many_unreadable_training_images_stop_the_run(run):
    run.remote["fr/train-00000-of-00002.parquet"][2][0] = b""
    with pytest.raises(SystemExit, match="1 of 3 images can't be read"):
        run()


def test_compared_files_are_not_downloaded_again(run):
    out = run("--max-files", "1")
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["files_compared"] == {"fr": "1/2", "en": "1/1"}
    first = list(run.downloads)
    out = run()
    assert run.downloads == [*first, "fr/train-00001-of-00002.parquet"]
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["training"]["fr"]["pages"] == 4
