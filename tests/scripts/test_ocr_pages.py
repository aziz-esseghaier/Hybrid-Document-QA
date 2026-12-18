"""Tests for the OCR script: image-folder mode, retries and the worker watchdog."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ocr_pages", ROOT / "scripts" / "ocr_pages.py")
ocr_pages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ocr_pages)

CFG = {"pipeline_version": "v1.6", "batch_size": 2, "pipeline_options": {}, "predict_options": {}}


def worker(images, stop_at=None):
    return argparse.Namespace(dataset="x", images=images, stop_at=stop_at, limit=None, worker_index=0, num_workers=1)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def fake_ocr(monkeypatch):
    """Replace PaddleOCR with upper-casing the image bytes; returns the batch sizes seen."""
    sizes = []

    def ocr_images(pipeline, data, **kwargs):
        sizes.append(len(data))
        return [d.decode().upper() for d in data]

    monkeypatch.setattr(ocr_pages, "gpu_names", lambda: [])
    monkeypatch.setattr(ocr_pages, "load_pipeline", lambda *args, **kwargs: None)
    monkeypatch.setattr(ocr_pages, "ocr_images", ocr_images)
    return sizes


def image_folder(tmp_path, names):
    folder = tmp_path / "images"
    folder.mkdir()
    for name in names:
        (folder / name).write_bytes(name.encode())
    return folder


def test_folder_images_are_read_by_page_id_and_resumed(tmp_path, monkeypatch):
    images = image_folder(tmp_path, ["a.jpg", "b.png", "c.jpg", "d.part"])  # d is still being written
    fake_ocr(monkeypatch)
    assert list(ocr_pages.image_files(images)) == ["a", "b", "c"]

    out = tmp_path / "ocr"
    out.mkdir()
    (out / "shard0.jsonl").write_text(json.dumps({"page_id": "b", "text": "B", "seconds": 1}) + "\n", encoding="utf-8")
    ocr_pages.run_worker(worker(images, stop_at=1.0), CFG, out)  # time is up before the first batch
    assert len(read(out / "shard0.jsonl")) == 1
    ocr_pages.run_worker(worker(images), CFG, out)
    assert {r["page_id"]: r["text"] for r in read(out / "shard0.jsonl")} == {"a": "A.JPG", "b": "B", "c": "C.JPG"}


def test_pages_to_retry_go_first_one_at_a_time(tmp_path, monkeypatch):
    images = image_folder(tmp_path, ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"])
    sizes = fake_ocr(monkeypatch)
    out = tmp_path / "ocr"
    out.mkdir()
    (out / "retry0.json").write_text(json.dumps(["d", "b"]), encoding="utf-8")
    ocr_pages.run_worker(worker(images), CFG, out)
    assert [r["page_id"] for r in read(out / "shard0.jsonl")] == ["d", "b", "a", "c", "e"]
    assert sizes == [1, 1, 2, 1]
    assert json.loads((out / "current0.json").read_text(encoding="utf-8")) == ["e"]


# Stand-in worker: OCRs its batch unless it holds a page named "hang" (sleeps) or "crash" (exits with an error).
FAKE_WORKER = """
import json, sys, time
from pathlib import Path
out, pages = Path(sys.argv[1]), sys.argv[2].split(",")
i = sys.argv[sys.argv.index("--worker-index") + 1]
shard, current, retry = out / f"shard{i}.jsonl", out / f"current{i}.json", out / f"retry{i}.json"
done = {json.loads(line)["page_id"] for line in shard.read_text().splitlines()} if shard.exists() else set()
first = json.loads(retry.read_text()) if retry.exists() else []
batches = [[p] for p in first if p not in done] + [[p for p in pages if p not in done and p not in first]]
for batch in filter(None, batches):
    current.write_text(json.dumps(batch))
    if "hang" in batch:
        time.sleep(600)
    if "crash" in batch:
        sys.exit(3)
    with shard.open("a") as f:
        f.writelines(json.dumps({"page_id": p, "text": p.upper(), "seconds": 1.0}) + "\\n" for p in batch)
"""


def run_supervised(tmp_path, monkeypatch, pages, stop_at=None):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    out = tmp_path / "ocr"
    out.mkdir()
    monkeypatch.setattr(ocr_pages, "POLL_SECONDS", 0.1)
    monkeypatch.setattr(ocr_pages, "MAX_RESTARTS", 3)
    given_up = ocr_pages.supervise([sys.executable, str(script), str(out), ",".join(pages)], 1, out, 2.0, stop_at)
    shard = out / "shard0.jsonl"
    return given_up, {r["page_id"]: r for r in read(shard)} if shard.exists() else {}


def test_a_stalled_batch_is_retried_page_by_page_and_the_stalling_page_given_up(tmp_path, monkeypatch, capsys):
    given_up, records = run_supervised(tmp_path, monkeypatch, ["a", "hang", "b", "crash"])
    assert given_up == []
    assert {p: r["text"] for p, r in records.items()} == {"a": "A", "b": "B", "hang": "", "crash": ""}
    assert records["hang"]["error"] == "no output for 0.0333333 min" and records["crash"]["error"] == "exit code 3"
    assert "retrying its 4 pages one at a time" in capsys.readouterr().out


def test_no_restart_after_the_time_limit(tmp_path, monkeypatch):
    given_up, records = run_supervised(tmp_path, monkeypatch, ["hang", "a"], stop_at=1.0)
    assert given_up == [] and records == {}  # stopped and not started again
    # A later run in the same session would retry the batch one page at a time.
    assert json.loads((tmp_path / "ocr" / "retry0.json").read_text(encoding="utf-8")) == ["hang", "a"]


def test_summary_leaves_failed_pages_out_of_the_timing():
    records = [{"page_id": "a", "text": "x" * 30, "seconds": 2.0}, {"page_id": "b", "text": "", "seconds": 0.0,
                                                                     "error": "exit code 3"}]
    summary = ocr_pages.summarize(records, 4, 2)
    assert (summary["pages_done"], summary["failed_pages"], summary["seconds_per_page_per_gpu"]) == (2, 1, 2.0)
    assert summary["near_empty_pages"] == 0
