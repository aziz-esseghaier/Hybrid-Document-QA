"""Make a review sheet of the dev answers the answer model got wrong, and count the causes read from it.

Usage:
    python scripts/error_sheet.py make --answers ANSWERS_DIR --out SHEET.md
    python scripts/error_sheet.py read --sheet SHEET.md --labels LABELS.txt [--reviewer claude]

`make` takes the answers analyze_errors.py blamed on the answer model (failed reply, said not found, wrong page,
misread) and joins ANSWERS_DIR/<dataset>/answers_<setting>.jsonl (answer_questions.py) with the page text the model
read (<DATA_ROOT>/derived/ocr/<dataset>/, cleaned and cut as in the prompt). Each block shows the question, reference
answers, answer and cited pages, and which reference numbers appear in the text read. The sheet contains document
text: keep it out of the repo. Next to it, SHEET.jsonl keeps the same hints without text.

LABELS.txt has one line per answer, "<number> <code> [note]", with a code from CODES. `read` writes the codes and their
counts, ids only, to <RESULTS_ROOT>/error_review/.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from doc_qa.core.config import get_settings, load_yaml, result_path
from doc_qa.core.parallel import read_jsonl, write_jsonl
from doc_qa.core.run_info import write_run_info
from doc_qa.ingest.text import clean_ocr_text

CODES = {
    "I": "incomplete",  # part of the core information, the rest left out
    "V": "wrong value",  # a wrong number, date, name or entity
    "O": "off target",  # answers another or broader question, or stays too vague
    "X": "extra wrong claim",  # the core is right, plus a wrong claim
    "N": "no answer",  # said not found, or no valid reply
    "J": "judge too strict",  # has the reference's core information
    "R": "reference problem",  # reference wrong or unclear, or an ambiguous question fairly read
}
ANSWER_CAUSES = ("failed reply", "said not found", "wrong page", "misread")
LABEL = re.compile(r"^(\d+)\s+([A-Z])\b(.*)$")
NUMBER = re.compile(r"\d+(?:[.,   ]\d+)*")
IMAGE = re.compile(r"<img\b|!\[", re.IGNORECASE)

INSTRUCTIONS = "# Answer-model errors on dev\n\nAfter each block, label it in the labels file: " + ", ".join(
    f"{code} = {name}" for code, name in CODES.items()
) + ".\n"


def numbers(text: str) -> set[str]:
    """Find the numbers in a text, as digit strings without separators.

    Args:
        text (str): Any text.

    Returns:
        set[str]: Digit strings of 2 digits or more ("12,5" and "12.5" both give "125").
    """
    return {digits for match in NUMBER.findall(text) if len(digits := re.sub(r"\D", "", match)) >= 2}


def page_hints(
    references: Sequence[str], relevant_read: Sequence[str], other_read: Sequence[str], raw: dict[str, str],
    texts: dict[str, str],
) -> dict[str, Any]:
    """Check which reference numbers appear in the text read, and what the relevant pages read contain.

    Args:
        references (Sequence[str]): Reference answers.
        relevant_read (Sequence[str]): Relevant page ids among the pages read.
        other_read (Sequence[str]): Other page ids read.
        raw (dict[str, str]): Raw OCR Markdown per page id.
        texts (dict[str, str]): Page text as the model read it, per page id.

    Returns:
        dict[str, Any]: {reference_numbers, in_relevant_text, in_other_text, missing (sorted), tables, images}; tables
            and images count the relevant pages read that have them.
    """
    wanted = set().union(*(numbers(ref) for ref in references)) if references else set()
    relevant = set().union(*(numbers(texts.get(p, "")) for p in relevant_read)) if relevant_read else set()
    other = set().union(*(numbers(texts.get(p, "")) for p in other_read)) if other_read else set()
    return {
        "reference_numbers": len(wanted),
        "in_relevant_text": len(wanted & relevant),
        "in_other_text": len(wanted & other),
        "missing": sorted(wanted - relevant - other),
        "tables": sum("<table" in raw.get(p, "").lower() for p in relevant_read),
        "images": sum(bool(IMAGE.search(raw.get(p, ""))) for p in relevant_read),
    }


def block(number: int, row: dict[str, Any], answer: dict[str, Any], hints: dict[str, Any], relevant: set[str]) -> str:
    """Write one answer's block of the sheet.

    Args:
        number (int): Position on the sheet, from 1.
        row (dict[str, Any]): Row of error_analysis/questions.jsonl.
        answer (dict[str, Any]): Row of answers_<setting>.jsonl.
        hints (dict[str, Any]): Output of page_hints.
        relevant (set[str]): Relevant page ids.

    Returns:
        str: Markdown block.
    """
    references = "\n".join(f"- {ref[:700]}" for ref in answer["reference_answers"][:3])
    cited = answer["cited"] or []
    relevant_read = [p for p in answer["given"] if p in relevant]
    text = answer.get("answer") or "(no valid reply)"
    found = "" if answer["found"] is not False else " (says the pages don't answer it)"
    missing = ", ".join(hints["missing"][:8])
    return (
        f"---\n### {number} · {row['query_id']} · {row['language']} · {row['label']} · {row['cause']}\n\n"
        f"**Question:** {answer['question']}\n\n**Reference:**\n{references}\n\n**Answer:** {text}{found}\n\n"
        f"Pages read {len(answer['given'])}, relevant {len(relevant_read)} of {len(relevant)}; cited "
        f"{sum(p in relevant for p in cited)} relevant, {sum(p not in relevant for p in cited)} other. "
        f"Relevant pages read with a table {hints['tables']}, with an image {hints['images']}. Reference numbers "
        f"{hints['reference_numbers']}: in relevant text {hints['in_relevant_text']}, in other text "
        f"{hints['in_other_text']}" + (f", nowhere: {missing}" if missing else "") + "\n"
    )


def make(answers_dir: Path, out: Path) -> None:
    """Write the review sheet and its text-free hints.

    Args:
        answers_dir (Path): Folder with <dataset>/answers_<setting>.jsonl.
        out (Path): Sheet path (Markdown); the hints go next to it as .jsonl.
    """
    settings = get_settings()
    analysis = settings.results_root / "error_analysis"
    summary = json.loads((analysis / "summary.json").read_text(encoding="utf-8"))
    max_chars = load_yaml(Path("configs/answer.yaml"))["max_text_chars"]
    rows = [r for r in read_jsonl([analysis / "questions.jsonl"]) if r["cause"] in ANSWER_CAUSES]

    setting = summary["setting"]
    blocks, hints_rows = [INSTRUCTIONS], []
    for dataset in summary["datasets"]:
        subset = [r for r in rows if r["query_id"].startswith(f"{dataset}/")]
        answers = {a["query_id"]: a for a in read_jsonl([answers_dir / dataset / f"answers_{setting}.jsonl"])}
        records_file = settings.results_root / "answer_answers" / dataset / f"records_{setting}.jsonl"
        records = {r["query_id"]: r for r in read_jsonl([records_file])}
        relevance = {r["query_id"]: r["pages"] for r in read_jsonl([result_path(f"results/qrels/{dataset}.jsonl")])}
        ocr_files = sorted((settings.data_root / "derived" / "ocr" / dataset).glob("shard*.jsonl"))
        raw = {r["page_id"]: r["text"] for r in read_jsonl(ocr_files)}
        texts = {page: clean_ocr_text(text).strip()[:max_chars] for page, text in raw.items()}
        for row in sorted(subset, key=lambda r: int(re.sub(r"\D", "", r["query_id"].split("/")[-1]) or 0)):
            answer = answers[row["query_id"]]
            if answer["given"] != records[row["query_id"]]["given"]:
                raise SystemExit(f"{row['query_id']}: the answers file and the answer records read different pages.")
            relevant = {p for p, grade in relevance[row["query_id"]].items() if grade > 0}
            relevant_read = [p for p in answer["given"] if p in relevant]
            other_read = [p for p in answer["given"] if p not in relevant]
            hints = page_hints(answer["reference_answers"], relevant_read, other_read, raw, texts)
            number = len(hints_rows) + 1
            blocks.append(block(number, row, answer, hints, relevant))
            hints_rows.append({"number": number, **{k: row[k] for k in ("query_id", "language", "label", "cause")},
                               **{k: v for k, v in hints.items() if k != "missing"}})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(blocks), encoding="utf-8")
    write_jsonl(out.with_suffix(".jsonl"), hints_rows)
    print(f"{len(hints_rows)} answers to review in {out}")


def read_labels(text: str, numbers_on_sheet: Sequence[int]) -> dict[int, str]:
    """Read the labels file and check that every answer on the sheet has exactly one valid code.

    Args:
        text (str): Labels file: "<number> <code> [note]" per line; blank lines and lines starting with # are skipped.
        numbers_on_sheet (Sequence[int]): Answer numbers on the sheet.

    Returns:
        dict[int, str]: Code per answer number.
    """
    codes: dict[int, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = LABEL.match(line)
        if not match or match.group(2) not in CODES:
            raise ValueError(f"Bad label line (want '<number> <code> [note]', code in {''.join(CODES)}): {line!r}")
        number = int(match.group(1))
        if number in codes:
            raise ValueError(f"Answer {number} is labeled twice.")
        codes[number] = match.group(2)
    missing, unknown = set(numbers_on_sheet) - set(codes), set(codes) - set(numbers_on_sheet)
    if missing or unknown:
        raise ValueError(f"Unlabeled answers {sorted(missing)[:10]}, labels for unknown answers {sorted(unknown)[:10]}.")
    return codes


def count(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Count the review codes, in CODES order.

    Args:
        rows (Sequence[dict[str, Any]]): Reviewed answers: {code}.

    Returns:
        dict[str, int]: Answers per code name.
    """
    counts = Counter(r["code"] for r in rows)
    return {name: counts[code] for code, name in CODES.items()}


def read(sheet: Path, labels: Path, reviewer: str) -> None:
    """Join the labels with the sheet's hints and write ids, codes and counts.

    Args:
        sheet (Path): The sheet made by `make`.
        labels (Path): The labels file.
        reviewer (str): Who reviewed, recorded in the summary.
    """
    hints = read_jsonl([sheet.with_suffix(".jsonl")])
    codes = read_labels(labels.read_text(encoding="utf-8"), [h["number"] for h in hints])
    rows = [{**h, "code": codes[h["number"]], "sub_cause": CODES[codes[h["number"]]]} for h in hints]
    wrong_values = [r for r in rows if r["code"] == "V" and r["reference_numbers"]]
    def split(key: str, values: Sequence[str]) -> dict[str, dict[str, int]]:
        return {value: count([r for r in rows if r[key] == value]) for value in values}

    summary = {
        "reviewer": reviewer,
        "answers": len(rows),
        "all": count(rows),
        "by_language": split("language", sorted({r["language"] for r in rows})),
        "by_cause": split("cause", ANSWER_CAUSES),
        "by_judge_label": split("label", sorted({r["label"] for r in rows})),
        "wrong_value_with_numbers": {
            "answers": len(wrong_values),
            "all_in_relevant_text": sum(r["in_relevant_text"] == r["reference_numbers"] for r in wrong_values),
            "none_in_relevant_text": sum(r["in_relevant_text"] == 0 for r in wrong_values),
        },
    }
    results_dir = get_settings().results_root / "error_review"
    write_run_info(results_dir, extra={"reviewer": reviewer})
    write_jsonl(results_dir / "labels.jsonl", [
        {k: r[k] for k in ("query_id", "language", "label", "cause", "code", "sub_cause")} for r in rows
    ])
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    """Make a sheet or read its labels."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["make", "read"])
    parser.add_argument("--answers", type=Path, help="make: folder with <dataset>/answers_<setting>.jsonl.")
    parser.add_argument("--out", type=Path, help="make: sheet path.")
    parser.add_argument("--sheet", type=Path, help="read: the sheet made by make.")
    parser.add_argument("--labels", type=Path, help="read: the labels file.")
    parser.add_argument("--reviewer", default="claude", help="read: who reviewed the sheet.")
    args = parser.parse_args()
    if args.action == "make":
        make(args.answers, args.out)
    else:
        read(args.sheet, args.labels, args.reviewer)


if __name__ == "__main__":
    main()
