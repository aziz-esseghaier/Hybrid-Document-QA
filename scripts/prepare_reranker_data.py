"""Build the reranker's training data from VDR: questions, each with its right page and wrong pages, and page text.

Usage:
    python scripts/prepare_reranker_data.py [--config configs/reranker_data.yaml]

Run it before and after the OCR. Each run reads the questions of every VDR file, without the images (about 40 GB to
download, one file at a time), and draws the same questions. While some of their pages have no text, it saves those
pages' images for ocr_pages.py. Once every page has text, it writes the files train_reranker.py reads.

One question per document. The VDR documents and pages listed by check_training_overlap.py are left out. Validation
and training share no document, not even through a wrong page.

Writes to <DATA_ROOT>/<data folder of the training config>/: images/ while pages lack text, then pages.jsonl
({page_id, text}), train.jsonl and validation.jsonl ({query_id, language, query, positive, negatives}).
Writes to <RESULTS_ROOT>/<name>/: summary.json, config.yaml, run_info.json. Counts only, no text.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

from doc_qa.core.config import get_settings, load_yaml, result_path
from doc_qa.core.parallel import read_jsonl, write_jsonl
from doc_qa.core.run_info import write_run_info
from doc_qa.ingest.vdr import document_of, iter_training_images, training_files
from doc_qa.retrieval.rerank import pair_ids

SPLITS = ("validation", "train")  # validation first: training then avoids its documents


# ---------------------------------------------------------------- VDR files


def read_index(path: Path) -> dict[str, Any]:
    """Read the page ids and questions of a VDR file, without its images.

    Args:
        path (Path): Parquet file.

    Returns:
        dict[str, Any]: "ids" (every page) and "questions" (id, query and wrong page ids of each page with a question).
    """
    rows = pq.read_table(path, columns=["id", "query", "negatives"]).to_pylist()
    return {
        "ids": [r["id"] for r in rows],
        "questions": [{"id": r["id"], "query": r["query"], "negatives": r["negatives"]} for r in rows if r["query"]],
    }


def save_images(path: Path, page_ids: set[str], folder: Path) -> int:
    """Save some page images of a VDR file as <page id>.jpg or .png.

    Args:
        path (Path): Parquet file.
        page_ids (set[str]): Pages to save.
        folder (Path): Image folder.

    Returns:
        int: Images saved.
    """
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for page_id, data in iter_training_images(path, page_ids):
        suffix = ".jpg" if data[:3] == b"\xff\xd8\xff" else ".png"
        partial = folder / f"{page_id}.part"
        partial.write_bytes(data)
        partial.replace(folder / f"{page_id}{suffix}")  # an image cut off mid-write is never read
        count += 1
    return count


# ---------------------------------------------------------------- questions


def sample_questions(
    questions: list[dict[str, Any]], usable: set[str], counts: dict[str, int], negatives: dict[str, int], seed: int
) -> list[dict[str, Any]]:
    """Draw one question per document: validation first, then training from the documents validation doesn't use.

    Args:
        questions (list[dict[str, Any]]): VDR questions of one language: id, query, negatives (most similar first).
        usable (set[str]): Pages that can be used: readable, outside the excluded documents.
        counts (dict[str, int]): Questions per split.
        negatives (dict[str, int]): Wrong pages per question, per split; the first usable ones are kept.
        seed (int): Random seed.

    Returns:
        list[dict[str, Any]]: Questions with "split", "query_id", "query", "positive" and "negatives".
    """
    rng = random.Random(seed)
    by_document = defaultdict(list)
    for question in sorted(questions, key=lambda q: q["id"]):
        if question["id"] in usable:
            by_document[document_of(question["id"])].append(question)
    documents = sorted(by_document)
    rng.shuffle(documents)
    picks = [rng.choice(by_document[doc]) for doc in documents]

    validation_documents: set[str] = set()
    sample = []
    for split in SPLITS:
        blocked = validation_documents if split == "train" else set()  # validation questions may share documents
        chosen = 0
        for question in picks:
            if chosen == counts[split]:
                break
            if document_of(question["id"]) in blocked:
                continue
            wrong = [
                p for p in question["negatives"] or []
                if p in usable and p != question["id"] and document_of(p) not in blocked
            ][: negatives[split]]
            if len(wrong) < negatives[split]:
                continue
            sample.append({
                "split": split, "query_id": question["id"], "query": question["query"],
                "positive": question["id"], "negatives": wrong,
            })
            chosen += 1
            if split == "validation":
                validation_documents.update(document_of(p) for p in [question["id"], *wrong])
    return sample


def keep_readable(
    sample: list[dict[str, Any]], texts: dict[str, str], prompt_length: Callable[[str, str], int], cfg: dict[str, Any]
) -> tuple[list[dict[str, Any]], Counter]:
    """Drop the questions whose right page has almost no text, or more than a training prompt holds.

    The reranker reads only the text, so it can't tell such a page is right.

    Args:
        sample (list[dict[str, Any]]): Output of `sample_questions`.
        texts (dict[str, str]): OCR text per page.
        prompt_length (Callable[[str, str], int]): Tokens of the uncut prompt for a question and a page text.
        cfg (dict[str, Any]): "min_chars", and the training prompt limit "max_tokens".

    Returns:
        tuple[list[dict[str, Any]], Counter]: Kept questions, and dropped questions per (split, reason).
    """
    kept, dropped = [], Counter()
    for question in sample:
        text = texts[question["positive"]]
        if len(text.strip()) < cfg["min_chars"]:
            dropped[question["split"], "right page without text"] += 1
        elif prompt_length(question["query"], text) > cfg["max_tokens"]:
            dropped[question["split"], "right page cut"] += 1
        else:
            kept.append(question)
    return kept, dropped


# ---------------------------------------------------------------- main


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file.

    Args:
        path (Path): File.

    Returns:
        list[dict[str, str]]: Rows.
    """
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_tokenizer(train_cfg: dict[str, Any]) -> Any:
    """Load the reranker's tokenizer.

    Args:
        train_cfg (dict[str, Any]): Training config.

    Returns:
        Any: Tokenizer.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(train_cfg["model"], revision=train_cfg["revision"])


def count_by_split(questions: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Count questions per split and language.

    Args:
        questions (list[dict[str, Any]]): Questions.

    Returns:
        dict[str, dict[str, int]]: Count per split, then language.
    """
    counts: dict[str, Counter] = {split: Counter() for split in SPLITS}
    for question in questions:
        counts[question["split"]][question["language"]] += 1
    return {split: dict(sorted(c.items())) for split, c in counts.items()}


def main() -> None:
    """Draw the questions, then save the images still to OCR, or write the training files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/reranker_data.yaml"))
    args = parser.parse_args()

    settings, cfg = get_settings(), load_yaml(args.config)
    train_cfg = load_yaml(Path(cfg["training_config"]))
    overlap = result_path(cfg["overlap"])
    vdr = yaml.safe_load((overlap / "config.yaml").read_text(encoding="utf-8"))["training"]  # the files it checked
    out_dir = settings.data_root / train_cfg["data"]
    raw_dir = settings.data_root / "raw" / "vdr"
    results_dir = settings.results_root / cfg["name"]
    write_run_info(results_dir, seed=cfg["seed"], extra={"training": {k: vdr[k] for k in ("repo", "revision")}})
    (results_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    def download(name: str) -> Path:
        path = hf_hub_download(vdr["repo"], name, repo_type="dataset", revision=vdr["revision"], local_dir=raw_dir)
        return Path(path)

    # 1. Page ids and questions of every VDR file.
    files = training_files(vdr["repo"], vdr["revision"], vdr["languages"])
    names = [name for lang_names in files.values() for name in lang_names]
    index = {}
    for n, name in enumerate(names, 1):
        cached = out_dir / "index" / f"{name.replace('/', '-')}.json"
        if not cached.exists():
            start = time.monotonic()
            path = download(name)
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.with_suffix(".tmp").write_text(json.dumps(read_index(path)), encoding="utf-8")
            cached.with_suffix(".tmp").replace(cached)
            path.unlink()
            print(f"[{n}/{len(names)}] {name}: read in {time.monotonic() - start:.0f} s", flush=True)
        index[name] = json.loads(cached.read_text(encoding="utf-8"))

    # 2. The questions, the same at every run.
    excluded = {row["document"] for row in read_csv(overlap / "excluded_documents.csv")}
    unreadable = {row["page_id"] for row in read_csv(overlap / "unreadable_pages.csv")}
    counts = {"train": cfg["train_questions"], "validation": cfg["validation_questions"]}
    negatives = {"train": train_cfg["train_negatives"], "validation": train_cfg["validation_negatives"]}
    sample, vdr_questions = [], {}
    for lang, lang_names in files.items():
        ids = [p for name in lang_names for p in index[name]["ids"]]
        usable = {p for p in ids if p not in unreadable and document_of(p) not in excluded}
        questions = [q for name in lang_names for q in index[name]["questions"]]
        vdr_questions[lang] = sum(q["id"] in usable for q in questions)
        sample += [{**q, "language": lang} for q in sample_questions(questions, usable, counts, negatives, cfg["seed"])]
    pages = {p for q in sample for p in [q["positive"], *q["negatives"]]}
    ocr_dir = settings.data_root / "derived" / "ocr" / cfg["ocr_dataset"]
    texts = {r["page_id"]: r["text"] for r in read_jsonl(sorted(ocr_dir.glob("shard*.jsonl"))) if r["page_id"] in pages}
    summary: dict[str, Any] = {
        "vdr_questions": vdr_questions,
        "sampled": count_by_split(sample),
        "pages": len(pages),
        "pages_with_text": len(texts),
    }

    # 3. Pages without text: save their images for the OCR.
    image_dir = out_dir / "images"
    missing = pages - texts.keys()
    if missing:
        have = {p.stem for p in image_dir.glob("*") if p.suffix in (".jpg", ".png")}
        for name in names:
            todo = (missing - have) & set(index[name]["ids"])
            if todo:
                path = download(name)
                print(f"{name}: {save_images(path, todo, image_dir)} images", flush=True)
                path.unlink()
        (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"\n{len(missing)} pages have no text yet. OCR them, then run this script again:\n"
              f"python scripts/ocr_pages.py --dataset {cfg['ocr_dataset']} --images {image_dir}")
        return

    # 4. Every page has text: write the training files.
    tokenizer = load_tokenizer(train_cfg)
    kept, dropped = keep_readable(
        sample, texts,
        lambda query, text: len(pair_ids(tokenizer, train_cfg["instruction"], query, text, 10**9)),
        {"min_chars": cfg["min_chars"], "max_tokens": train_cfg["max_tokens"]},
    )
    empty = [split for split in SPLITS if not any(q["split"] == split for q in kept)]
    if empty:
        raise SystemExit(f"No {' or '.join(empty)} question left: {dict(dropped)}")
    fields = ("query_id", "language", "query", "positive", "negatives")
    for split in SPLITS:
        write_jsonl(out_dir / f"{split}.jsonl", [{k: q[k] for k in fields} for q in kept if q["split"] == split])
    used = sorted({p for q in kept for p in [q["positive"], *q["negatives"]]})
    write_jsonl(out_dir / "pages.jsonl", [{"page_id": p, "text": texts[p]} for p in used])
    tokens = [len(tokenizer.encode(texts[p], add_special_tokens=False)) for p in used]
    summary.update({
        "kept": count_by_split(kept),
        "dropped": {split: {r: c for (s, r), c in sorted(dropped.items()) if s == split} for split in SPLITS},
        "page_tokens_p50": int(np.percentile(tokens, 50)),
        "page_tokens_p90": int(np.percentile(tokens, 90)),
    })
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nTraining files written to {out_dir}")


if __name__ == "__main__":
    main()
