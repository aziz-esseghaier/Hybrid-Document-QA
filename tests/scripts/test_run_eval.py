"""Tests for the full evaluation runner."""

import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("run_eval", ROOT / "scripts" / "run_eval.py")
run_eval = importlib.util.module_from_spec(spec)
sys.modules["run_eval"] = run_eval  # dataclasses look their module up
spec.loader.exec_module(run_eval)

CFG = {
    "role": "test", "text_source": "markdown",
    "configs": {key: f"configs/{key}.yaml" for key in ("text", "visual", "rerank", "fusion", "answer", "judges")},
}
CFGS = {
    "visual": {"name": "vis"}, "rerank": {"name": "rr"}, "fusion": {"results_name": "fus"},
    "answer": {"name": "answer", "pages": [5], "page_tokens": [1280]}, "judges": {"judge": "j"},
}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_answers_and_grading_are_done_when_every_question_is_covered(tmp_path):
    answers, verdicts = tmp_path / "answers", tmp_path / "verdicts"
    assert not run_eval.answers_done(answers, ["5x1280"])
    write(answers / "records_5x1280.jsonl", [{"query_id": "q1"}])
    (answers / "summary.json").write_text(json.dumps({"questions": 2}))
    assert not run_eval.answers_done(answers, ["5x1280"])
    write(answers / "records_5x1280.jsonl", [{"query_id": "q1"}, {"query_id": "q2"}, {"query_id": "q2"}])
    assert run_eval.answers_done(answers, ["5x1280"])
    write(verdicts / "verdicts_5x1280.jsonl", [{"query_id": "q1"}])
    assert not run_eval.judge_done(answers, verdicts, ["5x1280"])
    write(verdicts / "verdicts_5x1280.jsonl", [{"query_id": "q1"}, {"query_id": "q2"}])
    assert run_eval.judge_done(answers, verdicts, ["5x1280"])


def test_steps_run_in_order_and_skip_finished_results(tmp_path):
    results, data, text = tmp_path / "results", tmp_path / "data", tmp_path / "text"
    steps = run_eval.plan_steps(CFG, CFGS, ["a", "b"], results, data, text)
    names = [step.name for step in steps]
    assert names == [
        "judgments", "visual a", "visual b", "text search a", "text search b", "rerank a", "rerank b", "fusion",
        "answers a", "answers b", "grading a", "grading b", "answer accuracy",
    ]
    assert not any(step.done() for step in steps)
    (results / "vis_eval" / "a").mkdir(parents=True)
    (results / "vis_eval" / "a" / "metrics.json").write_text("{}")
    assert [step.name for step in steps if step.done()] == ["visual a"]
    grading = steps[names.index("grading a")]
    assert grading.datasets == [] and "--answers" in grading.commands[0]
    assert str(text / "answer" / "a") in grading.commands[0]
    assert len(steps[-1].commands) == 1


def test_a_second_prompt_is_answered_graded_and_compared_with_the_first(tmp_path):
    results, data, text = tmp_path / "results", tmp_path / "data", tmp_path / "text"
    cfgs = {**CFGS, "answer": {**CFGS["answer"], "prompts": ["short", "complete"]}}
    steps = {step.name: step for step in run_eval.plan_steps(CFG, cfgs, ["a"], results, data, text)}
    answers = results / "answer_answers" / "a"
    write(answers / "records_5x1280.jsonl", [{"query_id": "q1"}])
    (answers / "summary.json").write_text(json.dumps({"questions": 1}))
    assert not steps["answers a"].done()
    write(answers / "records_5x1280-complete.jsonl", [{"query_id": "q1"}])
    assert steps["answers a"].done()
    plain, compared = steps["answer accuracy"].commands
    assert "--setting" not in plain
    assert compared[-4:] == ["--setting", "5x1280-complete", "--baseline", "5x1280"]


def test_an_experiment_is_compared_with_its_baseline_without_rewriting_the_dev_accuracy(tmp_path):
    answer = {**CFGS["answer"], "prompts": ["complete"], "max_new_tokens": 1024, "baseline": "5x1280"}
    steps = run_eval.plan_steps(CFG, {**CFGS, "answer": answer}, ["a"], tmp_path / "r", tmp_path / "d", tmp_path / "t")
    (command,) = steps[-1].commands
    assert command[-4:] == ["--setting", "5x1280-complete-max1024", "--baseline", "5x1280"]
    assert run_eval.baseline_graded(CFGS["answer"], "j", tmp_path)  # no baseline named
    assert not run_eval.baseline_graded(answer, "j", tmp_path)
    write(tmp_path / "judge_j" / "a" / "verdicts_5x1280.jsonl", [{"query_id": "q1"}])
    assert run_eval.baseline_graded(answer, "j", tmp_path)


def test_seeding_copies_the_repo_results_without_replacing_files(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    write(repo / "results" / "qrels" / "a.jsonl", [{"query_id": "q1"}])
    write(repo / "results" / "kept.jsonl", [{"from": "repo"}])
    write(tmp_path / "root" / "kept.jsonl", [{"from": "session"}])
    monkeypatch.setattr(run_eval, "REPO_ROOT", repo)
    run_eval.seed_results(tmp_path / "root")
    assert (tmp_path / "root" / "qrels" / "a.jsonl").exists()
    assert "session" in (tmp_path / "root" / "kept.jsonl").read_text()
    run_eval.seed_results(repo / "results")  # the repo's own folder: nothing to do


def test_visual_cleanup_frees_the_page_vectors(tmp_path):
    data = tmp_path / "data"
    (data / "derived" / "visual" / "a" / "model" / "pages").mkdir(parents=True)
    steps = run_eval.plan_steps(CFG, CFGS, ["a"], tmp_path / "results", data, tmp_path / "text")
    next(step for step in steps if step.name == "visual a").cleanup()
    assert not (data / "derived" / "visual" / "a").exists()


def test_preparation_builds_page_text_only_once(tmp_path):
    commands = run_eval.preparation("a", CFG, tmp_path)
    assert [Path(cmd[1]).stem for cmd in commands] == ["download_data", "build_chunks"]
    assert commands[1][-2:] == ["--source", "markdown"]
    write(tmp_path / "derived" / "chunks" / "a" / "pages.jsonl", [{"page_id": "a/1", "text": ""}])
    assert [Path(cmd[1]).stem for cmd in run_eval.preparation("a", CFG, tmp_path)] == ["download_data"]


def test_run_stops_at_the_deadline_and_fails_loudly():
    start = time.monotonic()
    assert not run_eval.run([sys.executable, "-c", "import time; time.sleep(30)"], time.monotonic() + 1)
    assert time.monotonic() - start < 20
    assert run_eval.run([sys.executable, "-c", "pass"], time.monotonic() + 60)
    assert not run_eval.run([sys.executable, "-c", "pass"], time.monotonic() - 1)
    with pytest.raises(SystemExit):
        run_eval.run([sys.executable, "-c", "raise SystemExit(3)"], time.monotonic() + 60)


def test_pack_and_unpack_merge_the_folders(tmp_path):
    results, text = tmp_path / "results", tmp_path / "text"
    write(results / "x" / "rows.jsonl", [{"query_id": "q"}])
    write(text / "answer" / "a.jsonl", [{"answer": "secret"}])
    run_eval.pack({"results": results, "text": text}, tmp_path / "state.tar.gz")
    new_results, new_text = tmp_path / "new_results", tmp_path / "new_text"
    write(new_results / "kept.jsonl", [{"query_id": "k"}])
    run_eval.unpack(tmp_path / "state.tar.gz", {"results": new_results, "text": new_text})
    assert (new_results / "x" / "rows.jsonl").read_text() == (results / "x" / "rows.jsonl").read_text()
    assert (new_results / "kept.jsonl").exists() and (new_text / "answer" / "a.jsonl").exists()


def test_restore_accepts_a_packed_or_an_unpacked_state(tmp_path):
    saved = tmp_path / "saved"
    write(saved / "results" / run_eval.MANIFEST.removesuffix(".json") / "x.jsonl", [])
    (saved / "results" / run_eval.MANIFEST).write_text("{}")
    write(saved / "text" / "answer" / "a.jsonl", [{"answer": "secret"}])
    roots = {"results": tmp_path / "r1", "text": tmp_path / "t1"}
    run_eval.restore_from(saved, roots)  # unpacked: folders as they were
    assert (tmp_path / "r1" / run_eval.MANIFEST).exists() and (tmp_path / "t1" / "answer" / "a.jsonl").exists()
    packed = tmp_path / "packed"
    packed.mkdir()
    run_eval.pack({"results": saved / "results", "text": saved / "text"}, packed / run_eval.STATE_FILE)
    roots = {"results": tmp_path / "r2", "text": tmp_path / "t2"}
    run_eval.restore_from(packed, roots)
    assert (tmp_path / "r2" / run_eval.MANIFEST).exists() and (tmp_path / "t2" / "answer" / "a.jsonl").exists()
    with pytest.raises(SystemExit):
        run_eval.restore_from(tmp_path / "t2", roots)


def test_not_found_recognizes_a_missing_dataset():
    class Response:
        status_code = 404

    class ApiError(Exception):
        response = Response()

    assert run_eval.not_found(ApiError("missing"))
    assert run_eval.not_found(Exception("404 Client Error: Not Found"))
    assert run_eval.not_found(Exception('POST failed with: {"errors":["Not found"],"error":{"code":5}}'))
    assert not run_eval.not_found(Exception("403 Forbidden"))


def test_restore_downloads_instead_of_attaching_to_the_notebook(tmp_path, monkeypatch):
    saved = tmp_path / "saved"
    (saved / "results").mkdir(parents=True)
    (saved / "results" / run_eval.MANIFEST).write_text(json.dumps({"saved_at": "t", "note": "n"}))
    seen = {}

    def dataset_download(handle):
        seen["cache_disabled"] = os.environ.get("DISABLE_KAGGLE_CACHE")
        return str(saved)

    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(dataset_download=dataset_download))
    monkeypatch.delenv("DISABLE_KAGGLE_CACHE", raising=False)
    store = run_eval.StateStore("user/state", {"results": tmp_path / "r", "text": tmp_path / "t"})
    assert store.restore()
    assert seen["cache_disabled"] == "1"
