"""Find dev (ViDoRe V1/V2) and test (ViDoRe V3) pages in the training pages (VDR).

Usage:
    python scripts/check_training_overlap.py [--config configs/training_overlap.yaml] [--max-files N]

Needs every dev and test dataset (download_data.py), no GPU. Compares every VDR page with every dev and test page by
pixel correlation, one VDR file at a time: download, compare, delete. Files already compared in this session are
skipped. Dev pages are compared with test pages the same way. VDR images that can't be read are skipped and listed.

Writes to <RESULTS_ROOT>/<name>/: summary.json, excluded_documents.csv (VDR documents with a matching page, to leave
out of training), unreadable_pages.csv (VDR pages to leave out too), matches.csv, dev_test_matches.csv, config.yaml,
run_info.json, and side-by-side images for review in artifacts/. Ids and statistics only, no document text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download, list_repo_files

from doc_qa.core.config import get_settings, load_yaml
from doc_qa.core.parallel import write_csv
from doc_qa.core.run_info import write_run_info
from doc_qa.core.schemas import Benchmark
from doc_qa.evaluation.overlap import find_pixel_matches, non_blank_rows, page_views, side_by_side
from doc_qa.evaluation.vidore import iter_page_images, load_benchmarks

Pair = tuple[str, str, float]  # (page id, dev or test page id, correlation)

MAX_UNREADABLE_SHARE = 0.01  # above this in one file, the reader is at fault, not a few bad images


# ---------------------------------------------------------------- VDR files


def document_of(page_id: str) -> str:
    """Return the document hash in a VDR page id, `<language>_<page>_<document hash>`.

    Args:
        page_id (str): VDR page id.

    Returns:
        str: Document hash.
    """
    return page_id.rsplit("_", 1)[-1]


def training_files(repo: str, revision: str, languages: list[str]) -> dict[str, list[str]]:
    """List the VDR parquet files of each language.

    Args:
        repo (str): Dataset repo.
        revision (str): Dataset revision.
        languages (list[str]): Language folders.

    Returns:
        dict[str, list[str]]: File paths in the repo, per language.
    """
    names = list_repo_files(repo, repo_type="dataset", revision=revision)
    files = {lang: sorted(n for n in names if re.fullmatch(rf"{lang}/[^/]+\.parquet", n)) for lang in languages}
    missing = [lang for lang, paths in files.items() if not paths]
    if missing:
        raise SystemExit(f"No parquet files for {missing} in {repo}.")
    return files


def iter_training_images(path: Path, page_ids: set[str] | None = None) -> Iterator[tuple[str, bytes]]:
    """Stream the encoded page images of a VDR file.

    Args:
        path (Path): Parquet file.
        page_ids (set[str] | None): Pages to yield; None = all.

    Returns:
        Iterator[tuple[str, bytes]]: (page id, image bytes).
    """
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=32, columns=["id", "image"]):
            ids, images = batch.column("id"), batch.column("image")
            for i in range(batch.num_rows):
                page_id = ids[i].as_py()
                if page_ids is None or page_id in page_ids:
                    yield page_id, images[i].as_py()["bytes"]


def compare_file(
    path: Path, language: str, references: list[tuple[list[str], Any]], cfg: dict[str, Any], image_dir: Path
) -> dict[str, Any]:
    """Compare one VDR file's pages with the dev and test pages.

    Args:
        path (Path): Parquet file.
        language (str): The file's language.
        references (list[tuple[list[str], Any]]): Dev and test pages, as `non_blank_rows` outputs.
        cfg (dict[str, Any]): Config.
        image_dir (Path): Where the images of the similar pages go, named by page id.

    Returns:
        dict[str, Any]: "pages" (one record per page), "pairs" (correlation >= near_miss_correlation) and
            "unreadable" (pages whose image can't be read, not compared).
    """
    views = page_views(iter_training_images(path), cfg["verify_size"], cfg["workers"], skip_unreadable=True)
    records = pq.read_table(path, columns=["id", "query"]).to_pylist()
    bad = {r["id"] for r in records} - views.keys()
    unreadable = [
        {"page_id": page_id, "language": language, "bytes": len(data), "first_bytes": data[:16].hex()}
        for page_id, data in (iter_training_images(path, bad) if bad else ())
    ]
    if len(unreadable) > MAX_UNREADABLE_SHARE * len(records):
        raise SystemExit(f"{path.name}: {len(unreadable)} of {len(records)} images can't be read, e.g. {unreadable[:3]}")
    rows = non_blank_rows(views, cfg["min_ink_share"])
    pairs = [p for reference in references for p in find_pixel_matches(rows, reference, cfg["near_miss_correlation"])]

    image_dir.mkdir(parents=True, exist_ok=True)
    similar = {page_id for page_id, _, _ in pairs}
    if similar:
        for page_id, data in iter_training_images(path, similar):
            (image_dir / page_id).write_bytes(data)

    not_blank = set(rows[0])
    pages = [
        {"page_id": r["id"], "language": language, "query": bool(r["query"]),
         "blank": r["id"] in views and r["id"] not in not_blank}
        for r in records
    ]
    return {"pages": pages, "pairs": pairs, "unreadable": unreadable}


# ---------------------------------------------------------------- results


def excluded_documents(
    pages: list[dict[str, Any]], matches: list[Pair], page_doc: dict[str, str]
) -> list[dict[str, Any]]:
    """List the VDR documents with at least one page in the dev or test set.

    Args:
        pages (list[dict[str, Any]]): VDR page records.
        matches (list[Pair]): Confirmed pairs.
        page_doc (dict[str, str]): Dev and test page id -> document id.

    Returns:
        list[dict[str, Any]]: One row per document, most matched pages first.
    """
    matched: dict[str, list[Pair]] = defaultdict(list)
    for pair in matches:
        matched[document_of(pair[0])].append(pair)
    doc_pages: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in pages:
        doc_pages[document_of(page["page_id"])].append(page)
    rows = [
        {
            "document": doc,
            "languages": " ".join(sorted({p["language"] for p in doc_pages[doc]})),
            "pages": len(doc_pages[doc]),
            "queries": sum(p["query"] for p in doc_pages[doc]),
            "matched_pages": len({page_id for page_id, _, _ in pairs}),
            "max_correlation": max(correlation for _, _, correlation in pairs),
            "benchmark_documents": "; ".join(sorted({page_doc[target] for _, target, _ in pairs})),
        }
        for doc, pairs in matched.items()
    ]
    return sorted(rows, key=lambda r: (-r["matched_pages"], -r["max_correlation"], r["document"]))


def summarize_training(
    pages: list[dict[str, Any]],
    pairs: list[Pair],
    unreadable: list[dict[str, Any]],
    excluded: set[str],
    min_correlation: float,
) -> dict[str, dict[str, int]]:
    """Count the VDR pages, matches and exclusions of each language.

    Args:
        pages (list[dict[str, Any]]): VDR page records.
        pairs (list[Pair]): Similar pairs.
        unreadable (list[dict[str, Any]]): Pages whose image can't be read.
        excluded (set[str]): Excluded documents.
        min_correlation (float): Min correlation of a match.

    Returns:
        dict[str, dict[str, int]]: Counts per language.
    """
    best: dict[str, float] = defaultdict(float)
    for page_id, _, correlation in pairs:
        best[page_id] = max(best[page_id], correlation)
    summary = {}
    for language in dict.fromkeys(p["language"] for p in pages):
        own = [p for p in pages if p["language"] == language]
        dropped = [p for p in own if document_of(p["page_id"]) in excluded]
        scores = [best.get(p["page_id"], 0.0) for p in own]
        summary[language] = {
            "pages": len(own),
            "blank_pages": sum(p["blank"] for p in own),
            "unreadable_pages": sum(p["language"] == language for p in unreadable),
            "documents": len({document_of(p["page_id"]) for p in own}),
            "queries": sum(p["query"] for p in own),
            "matched_pages": sum(s >= min_correlation for s in scores),
            "near_miss_pages": sum(0 < s < min_correlation for s in scores),
            "excluded_documents": len({document_of(p["page_id"]) for p in dropped}),
            "excluded_pages": len(dropped),
            "excluded_queries": sum(p["query"] for p in dropped),
        }
    return summary


def summarize_benchmark(bench: Benchmark, found: set[str], not_blank: set[str]) -> dict[str, Any]:
    """Count a dev or test dataset's pages, documents and queries found in the training pages.

    Args:
        bench (Benchmark): Dataset.
        found (set[str]): Dev and test pages that match a training page.
        not_blank (set[str]): Dev and test pages that were compared.

    Returns:
        dict[str, Any]: Counts.
    """
    pages = found & bench.pages.keys()
    return {
        "role": bench.role,
        "pages": len(bench.pages),
        "blank_pages": len(bench.pages.keys() - not_blank),
        "documents": len(bench.documents),
        "queries": len(bench.queries),
        "pages_in_training": len(pages),
        "documents_in_training": len({bench.pages[p].doc_id for p in pages}),
        "queries_with_relevant_page_in_training": len({q.query_id for q in bench.qrels if q.page_id in pages}),
    }


def pairs_to_review(pairs: list[Pair], cfg: dict[str, Any]) -> dict[str, list[Pair]]:
    """Choose the pairs to look at: each page's best pair, closest to the threshold first.

    Args:
        pairs (list[Pair]): Similar pairs.
        cfg (dict[str, Any]): Config.

    Returns:
        dict[str, list[Pair]]: "confirmed" and "rejected" pairs.
    """
    best: dict[str, Pair] = {}
    for pair in pairs:
        if pair[0] not in best or pair[2] > best[pair[0]][2]:
            best[pair[0]] = pair
    ranked = sorted(best.values(), key=lambda p: p[2])
    confirmed = [p for p in ranked if p[2] >= cfg["min_pixel_correlation"]]
    rejected = [p for p in ranked if p[2] < cfg["min_pixel_correlation"]][::-1]
    return {"confirmed": confirmed[: cfg["max_pair_images"]], "rejected": rejected[: cfg["max_rejected_images"]]}


def benchmark_images(benches: list[Benchmark], page_ids: Iterable[str]) -> dict[str, bytes]:
    """Load the images of some dev and test pages.

    Args:
        benches (list[Benchmark]): Datasets.
        page_ids (Iterable[str]): Pages.

    Returns:
        dict[str, bytes]: Encoded image per page id.
    """
    wanted = set(page_ids)
    images: dict[str, bytes] = {}
    for bench in benches:
        own = wanted & bench.pages.keys()
        if own:
            images.update(iter_page_images(bench, own))
    return images


def save_pairs(pairs: list[Pair], images: dict[str, bytes], out_dir: Path) -> None:
    """Save pairs side by side as JPEG files, in order.

    Args:
        pairs (list[Pair]): Pairs.
        images (dict[str, bytes]): Encoded image per page id.
        out_dir (Path): Output folder; its earlier images are deleted.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    for n, (left, right, correlation) in enumerate(pairs):
        names = [re.sub(r"[^\w.-]+", "_", page_id)[-50:] for page_id in (left, right)]
        path = out_dir / f"{n:03d}_r{correlation:.3f}_{names[0]}__{names[1]}.jpg"
        side_by_side(images[left], images[right]).save(path, quality=85)


def pair_rows(pairs: list[Pair], min_correlation: float, first: str) -> list[dict[str, Any]]:
    """Format the confirmed pairs as CSV rows, highest correlation first.

    Args:
        pairs (list[Pair]): Similar pairs.
        min_correlation (float): Min correlation of a match.
        first (str): Column name of the first page.

    Returns:
        list[dict[str, Any]]: Rows.
    """
    confirmed = sorted((p for p in pairs if p[2] >= min_correlation), key=lambda p: (-p[2], p[0], p[1]))
    return [{first: a, "benchmark_page": b, "correlation": c} for a, b, c in confirmed]


# ---------------------------------------------------------------- main


def main() -> None:
    """Compare the training pages with the dev and test pages and write the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/training_overlap.yaml"))
    parser.add_argument("--max-files", type=int, help="VDR files per language, for a quick trial (default: all).")
    args = parser.parse_args()

    settings = get_settings()
    cfg = load_yaml(args.config)
    specs = load_yaml(Path(cfg["datasets_config"]))["datasets"]
    training, threshold = cfg["training"], cfg["min_pixel_correlation"]
    out_dir = settings.results_root / cfg["name"]
    write_run_info(out_dir, extra={
        "training": {k: training[k] for k in ("repo", "revision")},
        "datasets": {k: {"repo": s["repo"], "revision": s["revision"]} for k, s in specs.items()},
    })
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    files = training_files(training["repo"], training["revision"], training["languages"])
    todo = [(lang, name) for lang, names in files.items() for name in names[: args.max_files]]

    # 1. Dev and test pages.
    benches = load_benchmarks(specs, settings.data_root / "raw")
    views: dict[str, dict[str, Any]] = {"dev": {}, "test": {}}
    for bench in benches:
        print(f"Reading {len(bench.pages)} pages of {bench.name} ...", flush=True)
        views[bench.role].update(page_views(iter_page_images(bench), cfg["verify_size"], cfg["workers"]))
    dev, test = (non_blank_rows(views[role], cfg["min_ink_share"]) for role in ("dev", "test"))
    views.clear()
    dev_test_pairs = find_pixel_matches(dev, test, cfg["near_miss_correlation"])

    # 2. VDR, one file at a time. The cache folder depends on the settings, so a changed config starts over.
    key = hashlib.sha256(json.dumps([cfg, specs], sort_keys=True).encode()).hexdigest()[:12]
    cache_dir = settings.data_root / "derived" / cfg["name"] / key
    pages: list[dict[str, Any]] = []
    pairs: list[Pair] = []
    unreadable: list[dict[str, Any]] = []
    for n, (language, name) in enumerate(todo, 1):
        done = cache_dir / f"{name.replace('/', '-')}.json"
        if not done.exists():
            start = time.monotonic()
            path = Path(hf_hub_download(
                training["repo"], name, repo_type="dataset", revision=training["revision"],
                local_dir=settings.data_root / "raw" / "vdr",
            ))
            downloaded = time.monotonic()
            result = compare_file(path, language, [dev, test], cfg, cache_dir / "images")
            partial = done.with_suffix(".tmp")
            partial.write_text(json.dumps(result), encoding="utf-8")
            partial.replace(done)  # a file cut off mid-write never counts as done
            path.unlink()
            print(f"[{n}/{len(todo)}] {name}: {len(result['pages'])} pages, {len(result['pairs'])} similar pairs, "
                  f"{len(result['unreadable'])} unreadable images, "
                  f"download {downloaded - start:.0f} s, comparison {time.monotonic() - downloaded:.0f} s", flush=True)
        result = json.loads(done.read_text(encoding="utf-8"))
        pages += result["pages"]
        pairs += [tuple(p) for p in result["pairs"]]
        unreadable += result.get("unreadable", [])

    # 3. Results.
    matches = [p for p in pairs if p[2] >= threshold]
    page_doc = {page_id: page.doc_id for b in benches for page_id, page in b.pages.items()}
    excluded = excluded_documents(pages, matches, page_doc)
    found, not_blank = {target for _, target, _ in matches}, {*dev[0], *test[0]}
    summary = {
        "files_compared": {lang: f"{len(names[: args.max_files])}/{len(names)}" for lang, names in files.items()},
        "training": summarize_training(pages, pairs, unreadable, {r["document"] for r in excluded}, threshold),
        "benchmarks": {b.name: summarize_benchmark(b, found, not_blank) for b in benches},
        "dev_vs_test": {
            "matched_dev_pages": len(same := {a for a, _, c in dev_test_pairs if c >= threshold}),
            "near_miss_dev_pages": len({a for a, _, _ in dev_test_pairs} - same),
        },
    }
    write_csv(out_dir / "excluded_documents.csv", excluded)
    write_csv(out_dir / "unreadable_pages.csv", unreadable)
    write_csv(out_dir / "matches.csv", pair_rows(pairs, threshold, "training_page"))
    write_csv(out_dir / "dev_test_matches.csv", pair_rows(dev_test_pairs, threshold, "dev_page"))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4. Images to review.
    for folder, group in (("training", pairs), ("dev_test", dev_test_pairs)):
        for status, chosen in pairs_to_review(group, cfg).items():
            images = benchmark_images(benches, {p for pair in chosen for p in pair[:2]})
            if folder == "training":
                images.update({a: (cache_dir / "images" / a).read_bytes() for a, _, _ in chosen})
            save_pairs(chosen, images, out_dir / "artifacts" / f"{folder}_{status}")

    print(json.dumps(summary, indent=2))
    print(f"\n{len(excluded)} VDR documents to leave out of training: {out_dir / 'excluded_documents.csv'}")


if __name__ == "__main__":
    main()
