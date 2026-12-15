"""Tests for the OCR script's image-folder mode."""

import argparse
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ocr_pages", ROOT / "scripts" / "ocr_pages.py")
ocr_pages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ocr_pages)

CFG = {"pipeline_version": "v1.6", "batch_size": 2, "pipeline_options": {}, "predict_options": {}}


def worker(images, hours=None):
    return argparse.Namespace(dataset="x", images=images, hours=hours, limit=None, worker_index=0, num_workers=1)


def test_folder_images_are_read_by_page_id_and_resumed(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "b.png", "c.jpg", "d.part"):  # d is still being written
        (images / name).write_bytes(name.encode())
    monkeypatch.setattr(ocr_pages, "gpu_names", lambda: [])
    monkeypatch.setattr(ocr_pages, "load_pipeline", lambda *args, **kwargs: None)
    monkeypatch.setattr(ocr_pages, "ocr_images", lambda pipeline, data, **kwargs: [d.decode().upper() for d in data])
    assert list(ocr_pages.image_files(images)) == ["a", "b", "c"]

    out = tmp_path / "ocr"
    (out / "shard0.jsonl").parent.mkdir()
    (out / "shard0.jsonl").write_text(json.dumps({"page_id": "b", "text": "B", "seconds": 1}) + "\n", encoding="utf-8")
    clock = iter([0.0])  # the deadline is set at 0, then every reading is a day later
    monkeypatch.setattr(ocr_pages, "time", SimpleNamespace(monotonic=lambda: next(clock, 86400.0),
                                                           perf_counter=time.perf_counter))
    ocr_pages.run_worker(worker(images, hours=1), CFG, out)  # time is up before the first batch
    assert len((out / "shard0.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    ocr_pages.run_worker(worker(images), CFG, out)
    records = [json.loads(line) for line in (out / "shard0.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["page_id"]: r["text"] for r in records} == {"a": "A.JPG", "b": "B", "c": "C.JPG"}
