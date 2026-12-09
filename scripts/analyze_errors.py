"""Find where dev answers go wrong: in visual search, in the reranked order, or in the answer itself.

Usage:
    python scripts/analyze_errors.py [--datasets v2_esg_reports ...] [--judges-config configs/judges.yaml]
        [--answer-config configs/answer.yaml] [--fusion-config configs/fusion_rerank_tomoro_top20.yaml]

Each answer the judge did not grade correct gets one cause:
    failed reply    no valid reply after the retries
    visual miss     no relevant page in the visual top N (the pages the reranker scores)
    ranking miss    a relevant page in the visual top N, but none among the pages the answer model read
    said not found  a relevant page was read, but the model said the answer is not there
    wrong page      a relevant page was read, but the model cited only other pages
    misread         the model cited a relevant page and still answered wrongly
A visual miss points to the visual retriever, a ranking miss to the reranker, the rest to the answer model. Dev only.
Runs on saved answer records, verdicts, judgments and rankings, no GPU. Writes <RESULTS_ROOT>/error_analysis/
summary.json and questions.jsonl (ids and causes only, no document text).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from doc_qa.core.config import get_settings, load_yaml, result_path
from doc_qa.core.parallel import read_jsonl, write_jsonl
from doc_qa.core.run_info import write_run_info
from doc_qa.evaluation.answers import chosen_setting

CAUSES = ("failed reply", "visual miss", "ranking miss", "said not found", "wrong page", "misread")
RETRIEVAL = ("visual miss", "ranking miss")


def first_rank(ranking: Sequence[str], relevant: set[str]) -> int | None:
    """Find the rank of the first relevant page in a ranking.

    Args:
        ranking (Sequence[str]): Page ids, best first.
        relevant (set[str]): Relevant page ids.

    Returns:
        int | None: Rank from 1, or None when no relevant page is ranked.
    """
    return next((rank for rank, page in enumerate(ranking, 1) if page in relevant), None)


def error_cause(
    record: dict[str, Any], verdict: dict[str, Any], relevant: set[str], visual: Sequence[str], candidates: int
) -> str | None:
    """Name the cause of an answer the judge did not grade correct.

    Args:
        record (dict[str, Any]): Answer record: {given, found, cited}.
        verdict (dict[str, Any]): Judge verdict: {label, auto}.
        relevant (set[str]): Relevant page ids.
        visual (Sequence[str]): Visual ranking, best first.
        candidates (int): Pages the reranker scores, from the top of the visual ranking.

    Returns:
        str | None: One of CAUSES, or None for a correct answer.
    """
    if verdict["label"] == "correct":
        return None
    if verdict.get("auto"):
        return "failed reply"
    if not relevant & set(record["given"]):
        return "ranking miss" if relevant & set(visual[:candidates]) else "visual miss"
    if not record["found"]:
        return "said not found"
    return "misread" if relevant & set(record["cited"] or []) else "wrong page"


def load_questions(
    results_root: Path, dataset: str, judge: str, setting: str, fused: str, visual: str, candidates: int
) -> list[dict[str, Any]]:
    """Join a dataset's verdicts, answer records, judgments and rankings into one row per graded question.

    Args:
        results_root (Path): Results folder.
        dataset (str): Dataset key.
        judge (str): Judge name.
        setting (str): Answer setting, e.g. "5x1280".
        fused (str): Path pattern of the rankings the answer model read from, with {dataset}.
        visual (str): Path pattern of the visual rankings, with {dataset}.
        candidates (int): Pages the reranker scores.

    Returns:
        list[dict[str, Any]]: {query_id, group, language, label, cause, visual_rank, fused_rank, relevant_pages,
            coverage} per question; coverage is the share of the read pages that could be relevant and are.
    """
    verdicts = read_jsonl([results_root / f"judge_{judge}" / dataset / f"verdicts_{setting}.jsonl"])
    records = {
        r["query_id"]: r for r in read_jsonl([results_root / "answer_answers" / dataset / f"records_{setting}.jsonl"])
    }
    relevance = {r["query_id"]: r["pages"] for r in read_jsonl([result_path(f"results/qrels/{dataset}.jsonl")])}

    def rankings(pattern: str) -> dict[str, list[str]]:
        rows = read_jsonl([result_path(pattern.format(dataset=dataset))])
        return {r["query_id"]: [page for page, _ in r["pages"]] for r in rows}

    visual_rankings, fused_rankings = rankings(visual), rankings(fused)
    rows = []
    for verdict in verdicts:
        query_id = verdict["query_id"]
        record = records[query_id]
        relevant = {page for page, grade in relevance[query_id].items() if grade > 0}
        given = set(record["given"])
        rows.append({
            "query_id": query_id,
            "group": f"{dataset}/{verdict['language']}",
            "language": verdict["language"],
            "label": verdict["label"],
            "cause": error_cause(record, verdict, relevant, visual_rankings[query_id], candidates),
            "visual_rank": first_rank(visual_rankings[query_id], relevant),
            "fused_rank": first_rank(fused_rankings[query_id], relevant),
            "relevant_pages": len(relevant),
            "coverage": round(len(relevant & given) / min(len(relevant), len(given)), 4) if given else 0.0,
        })
    return rows


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count the causes of wrong answers in a set of questions.

    Args:
        rows (Sequence[dict[str, Any]]): Questions from load_questions.

    Returns:
        dict[str, Any]: Questions, answers not correct, each cause's count (and how many of them were partially
            correct), the share of wrong answers due to retrieval, ranking misses whose first relevant page was in the
            fused top 10, and the mean coverage of correct and wrong answers when a relevant page was read.
    """
    wrong = [r for r in rows if r["cause"]]
    causes = {
        cause: {
            "count": sum(r["cause"] == cause for r in wrong),
            "partially_correct": sum(r["cause"] == cause and r["label"] == "partially correct" for r in wrong),
        }
        for cause in CAUSES
    }
    read = [r for r in rows if r["coverage"] > 0]

    def mean_coverage(subset: list[dict[str, Any]]) -> float | None:
        return round(float(np.mean([r["coverage"] for r in subset])), 4) if subset else None

    return {
        "questions": len(rows),
        "not_correct": len(wrong),
        "causes": causes,
        "retrieval_share": round(sum(r["cause"] in RETRIEVAL for r in wrong) / len(wrong), 4) if wrong else None,
        "ranking_miss_in_fused_top10": sum(
            r["cause"] == "ranking miss" and r["fused_rank"] is not None and r["fused_rank"] <= 10 for r in wrong
        ),
        "coverage_when_read": {
            "correct": mean_coverage([r for r in read if not r["cause"]]),
            "not_correct": mean_coverage([r for r in read if r["cause"]]),
        },
    }


def main() -> None:
    """Join the saved results, name the cause of each wrong answer and write the summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", help="Default: every dev dataset graded for the setting.")
    parser.add_argument("--judges-config", type=Path, default=Path("configs/judges.yaml"))
    parser.add_argument("--answer-config", type=Path, default=Path("configs/answer.yaml"))
    parser.add_argument("--fusion-config", type=Path, default=Path("configs/fusion_rerank_tomoro_top20.yaml"))
    args = parser.parse_args()

    settings = get_settings()
    judge = load_yaml(args.judges_config)["judge"]
    answer_cfg = load_yaml(args.answer_config)
    fusion_cfg = load_yaml(args.fusion_config)
    specs = load_yaml(Path(answer_cfg["datasets_config"]))["datasets"]
    setting = chosen_setting(answer_cfg)
    source, candidates = fusion_cfg["restrict"]["rerank"]
    if source != "visual":
        raise SystemExit(f"Expected the reranker to score the visual top pages, got {source}.")

    judged = sorted(p.parent.name for p in (settings.results_root / f"judge_{judge}").glob(f"*/verdicts_{setting}.jsonl"))
    datasets = args.datasets or [d for d in judged if d in specs and specs[d]["role"] == "dev"]
    if not datasets or any(specs[d]["role"] != "dev" for d in datasets):
        raise SystemExit(f"Give dev datasets graded by {judge} for setting {setting} (run judge_answers.py).")

    rows = [
        row
        for dataset in datasets
        for row in load_questions(
            settings.results_root, dataset, judge, setting, answer_cfg["rankings"]["dev"],
            fusion_cfg["rankings"]["visual"], int(candidates),
        )
    ]
    parts = {"all": rows}
    for language in sorted({r["language"] for r in rows}):
        parts[language] = [r for r in rows if r["language"] == language]
    summary: dict[str, Any] = {
        "judge": judge, "setting": setting, "datasets": datasets, "candidates": int(candidates),
        **{name: summarize(subset) for name, subset in parts.items()},
        "groups": {g: summarize([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
    }

    results_dir = settings.results_root / "error_analysis"
    write_run_info(results_dir, extra={"judge": judge, "setting": setting, "datasets": datasets})
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_jsonl(results_dir / "questions.jsonl", rows)

    print(f"dev: judge {judge}, setting {setting}, reranker scores the visual top {candidates}, {len(rows)} questions")
    print(f"{'':<30}{'n':>5}{'wrong':>7}" + "".join(f"{c:>16}" for c in CAUSES) + f"{'retrieval':>11}")
    for name, part in [*summary["groups"].items(), *((n, summary[n]) for n in parts)]:
        share = part["retrieval_share"]
        print(f"{name:<30}{part['questions']:>5}{part['not_correct']:>7}"
              + "".join(f"{part['causes'][c]['count']:>16}" for c in CAUSES)
              + f"{'' if share is None else f'{share:.0%}':>11}")
    overall = summary["all"]
    print(f"Ranking misses with a relevant page in the fused top 10: {overall['ranking_miss_in_fused_top10']} of "
          f"{overall['causes']['ranking miss']['count']}")
    print(f"Coverage of relevant pages when one was read: correct {overall['coverage_when_read']['correct']}, "
          f"not correct {overall['coverage_when_read']['not_correct']}")


if __name__ == "__main__":
    main()
