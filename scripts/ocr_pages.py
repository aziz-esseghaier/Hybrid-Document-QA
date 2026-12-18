"""OCR a dataset's page images with PaddleOCR-VL, one worker per GPU. Resumable.

Usage:
    python scripts/ocr_pages.py --dataset v2_esg_reports [--limit 20] [--workers 2] [--hours 10]
    python scripts/ocr_pages.py --dataset NAME --images DIR

--images reads the images of a folder instead, named <page id>.jpg or .png. --hours stops starting new pages after
that time, to leave the session time to save the text.

A worker that fails, or writes nothing for `stall_minutes`, is stopped and restarted. It first retries the batch it was
on one page at a time. A page that fails or stalls on its own is saved with empty text and an "error", so no later run
tries it again.

Writes <DATA_ROOT>/derived/ocr/<dataset>/shard*.jsonl ({page_id, text, seconds[, error]}) and
<RESULTS_ROOT>/ocr/<dataset>/: config.yaml, run_info.json, summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from itertools import chain
from pathlib import Path
from typing import Any

import yaml

from doc_qa.core.config import get_settings, load_yaml
from doc_qa.core.parallel import append_jsonl, batched, read_jsonl
from doc_qa.core.run_info import gpu_names, write_run_info
from doc_qa.core.schemas import Benchmark
from doc_qa.evaluation.vidore import iter_page_images, load_benchmark
from doc_qa.ingest.ocr import load_pipeline, ocr_images

IMAGE_SUFFIXES = (".jpg", ".png")
POLL_SECONDS = 30
MAX_RESTARTS = 10  # per worker; a worker that keeps failing without a page to blame is given up


def select_pages(page_ids: list[str], limit: int | None) -> list[str]:
    """Return all page ids, or `limit` of them spread evenly, in sorted order.

    Args:
        page_ids (list[str]): Page ids.
        limit (int | None): Max pages; None = all.

    Returns:
        list[str]: Selected ids.
    """
    ids = sorted(page_ids)
    if not limit or limit >= len(ids):
        return ids
    step = len(ids) / limit
    return [ids[int(i * step)] for i in range(limit)]


def image_files(folder: Path) -> dict[str, Path]:
    """List the page images of a folder.

    Args:
        folder (Path): Folder of <page id>.jpg or .png files.

    Returns:
        dict[str, Path]: Image file per page id.
    """
    return {p.stem: p for p in sorted(folder.iterdir()) if p.suffix in IMAGE_SUFFIXES}


def worker_files(out_dir: Path, index: int) -> tuple[Path, Path, Path]:
    """Return a worker's files: its shard, the batch it is on, and the pages to retry one at a time.

    Args:
        out_dir (Path): Shard folder.
        index (int): Worker index.

    Returns:
        tuple[Path, Path, Path]: shard<i>.jsonl, current<i>.json, retry<i>.json.
    """
    return out_dir / f"shard{index}.jsonl", out_dir / f"current{index}.json", out_dir / f"retry{index}.json"


def load(dataset: str, cfg: dict[str, Any]) -> tuple[Benchmark, dict[str, Any]]:
    """Load a dataset and its config entry.

    Args:
        dataset (str): Dataset key.
        cfg (dict[str, Any]): OCR config.

    Returns:
        tuple[Benchmark, dict[str, Any]]: Dataset and its datasets.yaml entry.
    """
    spec = load_yaml(Path(cfg["datasets_config"]))["datasets"][dataset]
    return load_benchmark(dataset, spec, get_settings().data_root / "raw"), spec


def run_worker(args: argparse.Namespace, cfg: dict[str, Any], out_dir: Path) -> None:
    """OCR this worker's share of the pages not done yet, the pages to retry first.

    Args:
        args (argparse.Namespace): CLI arguments (with worker index and count).
        cfg (dict[str, Any]): OCR config.
        out_dir (Path): Shard folder.
    """
    tag = f"[worker {args.worker_index}]"
    shard, current, retry_file = worker_files(out_dir, args.worker_index)
    if args.images:
        files = image_files(args.images)
        page_ids, read = list(files), lambda ids: ((p, files[p].read_bytes()) for p in ids)
    else:
        bench, _ = load(args.dataset, cfg)
        page_ids, read = list(bench.pages), lambda ids: iter_page_images(bench, ids)
    done = {r["page_id"] for r in read_jsonl(out_dir.glob("shard*.jsonl"))}
    mine = select_pages(page_ids, args.limit)[args.worker_index :: args.num_workers]
    todo = [p for p in mine if p not in done]
    todo_set = set(todo)
    retry = json.loads(retry_file.read_text(encoding="utf-8")) if retry_file.exists() else []
    retry = [p for p in retry if p in todo_set]
    retry_set = set(retry)
    rest = [p for p in todo if p not in retry_set]
    note = f", {len(retry)} retried one at a time" if retry else ""
    print(f"{tag} {len(todo)} pages to OCR, {len(mine) - len(todo)} already done{note}", flush=True)
    if not todo:
        return

    pipeline = load_pipeline(cfg["pipeline_version"], "gpu:0" if gpu_names() else "cpu", **cfg["pipeline_options"])
    count = 0
    batches = chain(batched(read(retry), 1) if retry else [], batched(read(rest), cfg["batch_size"]))
    for batch in batches:
        if args.stop_at and time.time() > args.stop_at:
            print(f"{tag} --hours reached, stopping at {count}/{len(todo)}", flush=True)
            break
        current.write_text(json.dumps([pid for pid, _ in batch]), encoding="utf-8")  # read if this batch hangs
        start = time.perf_counter()
        texts = ocr_images(pipeline, [data for _, data in batch], **cfg["predict_options"])
        seconds = (time.perf_counter() - start) / len(batch)
        append_jsonl(shard, [{"page_id": pid, "text": t, "seconds": round(seconds, 3)} for (pid, _), t in zip(batch, texts)])
        count += len(batch)
        print(f"{tag} {count}/{len(todo)} ({seconds:.1f} s/page)", flush=True)


def handle_stopped(out_dir: Path, index: int, reason: str) -> None:
    """Deal with the batch a stopped worker was on: retry it page by page, or give up on its single page.

    Args:
        out_dir (Path): Shard folder.
        index (int): Worker index.
        reason (str): Why the worker stopped, saved with a page given up on.
    """
    shard, current, retry_file = worker_files(out_dir, index)
    if not current.exists():
        return
    done = {r["page_id"] for r in read_jsonl([shard])}
    pending = [p for p in json.loads(current.read_text(encoding="utf-8")) if p not in done]
    current.unlink()
    if len(pending) > 1:
        retry_file.write_text(json.dumps(pending), encoding="utf-8")
        print(f"[supervisor] worker {index}: {reason}; retrying its {len(pending)} pages one at a time", flush=True)
    elif pending:
        append_jsonl(shard, [{"page_id": pending[0], "text": "", "seconds": 0.0, "error": reason}])
        print(f"[supervisor] worker {index}: {reason} on page {pending[0]}; saved with empty text", flush=True)


def supervise(cmd: list[str], num_workers: int, out_dir: Path, stall_seconds: float, stop_at: float | None) -> list[int]:
    """Run one worker per GPU, restarting a worker that fails or stalls. None is restarted after `stop_at`.

    Args:
        cmd (list[str]): Worker command, without the worker arguments.
        num_workers (int): Workers, one per GPU.
        out_dir (Path): Shard folder.
        stall_seconds (float): A worker whose shard doesn't grow for this long is stopped.
        stop_at (float | None): Time (`time.time()`) after which workers start no new batch.

    Returns:
        list[int]: Workers given up on after MAX_RESTARTS restarts.
    """
    def start(index: int) -> subprocess.Popen:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(index)}
        return subprocess.Popen([*cmd, "--worker-index", str(index), "--num-workers", str(num_workers)], env=env)

    def shard_size(index: int) -> int:
        shard = worker_files(out_dir, index)[0]
        return shard.stat().st_size if shard.exists() else 0

    procs = {i: start(i) for i in range(num_workers)}
    sizes = {i: shard_size(i) for i in procs}
    last_change = dict.fromkeys(procs, time.monotonic())
    restarts = dict.fromkeys(procs, 0)
    given_up = []
    while procs:
        time.sleep(POLL_SECONDS)
        for i, proc in list(procs.items()):
            code = proc.poll()
            if shard_size(i) != sizes[i]:
                sizes[i], last_change[i] = shard_size(i), time.monotonic()
            if code == 0:
                del procs[i]
                continue
            if code is None:
                if time.monotonic() - last_change[i] < stall_seconds:
                    continue
                proc.kill()
                proc.wait()
                reason = f"no output for {stall_seconds / 60:g} min"
            else:
                reason = f"exit code {code}"
            handle_stopped(out_dir, i, reason)
            if stop_at and time.time() > stop_at:
                print(f"[supervisor] worker {i}: {reason}, after --hours; not restarted", flush=True)
                del procs[i]
            elif restarts[i] == MAX_RESTARTS:
                print(f"[supervisor] worker {i}: {reason}; given up after {MAX_RESTARTS} restarts", flush=True)
                given_up.append(i)
                del procs[i]
            else:
                restarts[i] += 1
                procs[i] = start(i)
                sizes[i], last_change[i] = shard_size(i), time.monotonic()
    return given_up


def summarize(records: list[dict[str, Any]], total_pages: int, workers: int) -> dict[str, Any]:
    """Summarize OCR progress and speed.

    Args:
        records (list[dict[str, Any]]): OCR records, one per page.
        total_pages (int): Pages in the dataset.
        workers (int): Parallel workers.

    Returns:
        dict[str, Any]: Summary.
    """
    ok = [r for r in records if not r.get("error")]
    if not ok:
        return {"pages_done": len(records), "pages_total": total_pages, "failed_pages": len(records) - len(ok)}
    seconds = sum(r["seconds"] for r in ok) / len(ok)
    return {
        "pages_done": len(records),
        "pages_total": total_pages,
        "failed_pages": len(records) - len(ok),
        "seconds_per_page_per_gpu": round(seconds, 2),
        "pages_per_hour": round(3600 * workers / seconds) if seconds else None,
        "hours_left": round((total_pages - len(records)) * seconds / workers / 3600, 2),
        "near_empty_pages": sum(1 for r in ok if len(r["text"].strip()) < 20),
        "mean_chars": round(sum(len(r["text"]) for r in ok) / len(ok)),
    }


def main() -> None:
    """Launch one OCR worker per GPU, watch them, then summarize."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/ocr.yaml"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--limit", type=int, help="OCR only this many pages, spread over the dataset.")
    parser.add_argument("--workers", type=int, help="Default: number of GPUs (1 on CPU).")
    parser.add_argument("--images", type=Path, help="OCR the images of this folder instead of a dataset's.")
    parser.add_argument("--hours", type=float, help="Start no new page after this many hours.")
    parser.add_argument("--stop-at", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--num-workers", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    settings = get_settings()
    cfg = load_yaml(args.config)
    out_dir = settings.data_root / "derived" / "ocr" / args.dataset
    if args.worker_index is not None:
        run_worker(args, cfg, out_dir)
        return

    if args.images:
        page_ids, extra = set(image_files(args.images)), None
    else:
        bench, spec = load(args.dataset, cfg)
        page_ids, extra = set(bench.pages), {"dataset": {"repo": spec["repo"], "revision": spec["revision"]}}
    results_dir = settings.results_root / "ocr" / args.dataset
    write_run_info(results_dir, extra=extra)
    (results_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    workers = args.workers or max(1, len(gpu_names()))
    stop_at = time.time() + 3600 * args.hours if args.hours else None
    cmd = [sys.executable, str(Path(__file__).resolve()), "--config", str(args.config), "--dataset", args.dataset]
    for flag, value in (("--limit", args.limit), ("--images", args.images), ("--stop-at", stop_at)):
        if value:
            cmd += [flag, str(value)]
    out_dir.mkdir(parents=True, exist_ok=True)
    given_up = supervise(cmd, workers, out_dir, 60 * cfg["stall_minutes"], stop_at)

    records = {r["page_id"]: r for r in read_jsonl(sorted(out_dir.glob("shard*.jsonl")))}
    # Pages OCR'd in an earlier session may have no image in the folder any more.
    summary = summarize(list(records.values()), len(page_ids | records.keys()), workers)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if given_up:
        raise SystemExit(f"Workers {given_up} kept failing; the pages they finished are saved.")


if __name__ == "__main__":
    main()
