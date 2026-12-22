"""Fine-tune the text reranker with LoRA to rank each question's right page above its wrong ones.

Usage:
    torchrun --nproc_per_node 2 scripts/train_reranker.py [--config configs/train_reranker.yaml] [--trial]

--trial runs 10 steps on the questions with the longest pages, to check memory and speed; it uploads nothing.

Reads <DATA_ROOT>/<data>/: pages.jsonl ({page_id, text}), train.jsonl and validation.jsonl ({query_id, language, query,
positive, negatives}, with page ids). Checkpoints go to a private Hub repo, and a new session resumes from the last one.
Writes <RESULTS_ROOT>/<name>/: summary.json (validation before and after), log.jsonl, config.yaml, run_info.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from doc_qa.core.config import get_settings, load_yaml
from doc_qa.core.parallel import read_jsonl, write_jsonl
from doc_qa.core.run_info import write_run_info
from doc_qa.retrieval.rerank import load_reranker, pair_ids

TRIAL_STEPS = 10


# ---------------------------------------------------------------- data


def load_questions(
    data_dir: Path, split: str, negatives: int, tokenizer: Any, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Build the prompts of each question: the right page first, then its wrong pages.

    Args:
        data_dir (Path): Training data folder.
        split (str): "train" or "validation".
        negatives (int): Wrong pages per question; questions with fewer are skipped.
        tokenizer (Any): Reranker tokenizer.
        cfg (dict[str, Any]): Config.

    Returns:
        list[dict[str, Any]]: "language" and "prompts" (token ids, one list per page) per question.
    """
    texts = {row["page_id"]: row["text"] for row in read_jsonl([data_dir / "pages.jsonl"])}
    questions = []
    for row in read_jsonl([data_dir / f"{split}.jsonl"]):
        if len(row["negatives"]) < negatives:
            continue
        pages = [row["positive"], *row["negatives"][:negatives]]
        prompts = [pair_ids(tokenizer, cfg["instruction"], row["query"], texts[p], cfg["max_tokens"]) for p in pages]
        questions.append({"language": row["language"], "prompts": prompts})
    if not questions:
        raise SystemExit(f"No {split} questions in {data_dir}.")
    return questions


def collate(questions: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    """Pad the prompts of some questions into one batch.

    Args:
        questions (list[dict[str, Any]]): Output of `load_questions`.
        tokenizer (Any): Reranker tokenizer (left padding).

    Returns:
        dict[str, Any]: Model inputs, and "labels": the position of each question's right page, always 0.
    """
    import torch

    prompts = [prompt for question in questions for prompt in question["prompts"]]
    batch = tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt")
    return {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "labels": torch.zeros(len(questions), dtype=torch.long),
    }


# ---------------------------------------------------------------- loss and metrics


def ranking_trainer(yes: int, no: int, **kwargs: Any) -> Any:
    """Create a Trainer whose loss is the softmax cross-entropy over each question's pages.

    Pages are scored as in the pipeline, logit("yes") - logit("no"). The loss is low when the right page scores above
    the wrong ones.

    Args:
        yes (int): Token id of "yes".
        no (int): Token id of "no".
        **kwargs (Any): Trainer arguments.

    Returns:
        Any: Trainer.
    """
    import torch
    from transformers import Trainer

    class RankingTrainer(Trainer):
        loss_is_scaled_for_ga = False  # compute_loss returns a mean, so Trainer divides it by the accumulation steps

        def compute_loss(
            self, model: Any, inputs: Any, return_outputs: bool = False, num_items_in_batch: Any = None
        ) -> Any:
            logits = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                logits_to_keep=1,  # only the next-token logits are needed
                use_cache=False,
            ).logits[:, -1, :]
            scores = (logits[:, yes] - logits[:, no]).float().view(len(inputs["labels"]), -1)
            loss = torch.nn.functional.cross_entropy(scores, inputs["labels"])
            return (loss, {"scores": scores}) if return_outputs else loss

    return RankingTrainer(**kwargs)


def ranking_metrics(scores: np.ndarray, languages: list[str]) -> dict[str, float]:
    """Measure how high the right page ranks, overall and per language. Ties count against it.

    Args:
        scores (np.ndarray): (questions, pages) scores, right page first.
        languages (list[str]): Language per question.

    Returns:
        dict[str, float]: "mrr" and "top1" (share of questions whose right page ranks first), then per language.
    """
    ranks = 1 + (scores[:, 1:] >= scores[:, :1]).sum(axis=1)
    groups = {"": np.ones(len(ranks), dtype=bool)}
    groups.update({f"_{lang}": np.array(languages) == lang for lang in sorted(set(languages))})
    metrics = {}
    for suffix, keep in groups.items():
        metrics[f"mrr{suffix}"] = round(float((1 / ranks[keep]).mean()), 4)
        metrics[f"top1{suffix}"] = round(float((ranks[keep] == 1).mean()), 4)
    return metrics


# ---------------------------------------------------------------- tracking and checkpoints


def wandb_callback(cfg: dict[str, Any], folder: Path) -> Any:
    """Start a W&B run and return the callback that sends it the metrics.

    The key comes from WANDB_API_KEY or `wandb login`. Git remote, hostname, code and console output are not sent.

    Args:
        cfg (dict[str, Any]): Config; its name is the run id, so a resumed training continues the same run.
        folder (Path): Where W&B keeps its local files.

    Returns:
        Any: Trainer callback, or None if W&B can't start (training goes on without it).
    """
    import wandb
    from transformers import TrainerCallback

    try:
        run = wandb.init(
            project=cfg["wandb_project"], id=cfg["name"], name=cfg["name"], resume="allow", config=cfg, dir=folder,
            settings=wandb.Settings(
                host="private", x_disable_meta=True, disable_git=True, disable_code=True, console="off"
            ),
        )
    except wandb.Error as error:
        print(f"WARNING: training without W&B: {error}", flush=True)
        return None
    run.define_metric("*", step_metric="step")

    class SendMetrics(TrainerCallback):
        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
            run.log({**(logs or {}), "step": state.global_step})

    return SendMetrics()


def last_checkpoint(out_dir: Path, repo_id: str | None, token: str | None) -> str | None:
    """Find the checkpoint to resume from: on disk, else the last one on the Hub.

    Args:
        out_dir (Path): Local checkpoint folder.
        repo_id (str | None): Hub repo, or None to look on disk only.
        token (str | None): Hugging Face token; the repo is private.

    Returns:
        str | None: Checkpoint folder, or None to start from the beginning.
    """
    from huggingface_hub import snapshot_download
    from transformers.trainer_utils import get_last_checkpoint

    local = get_last_checkpoint(str(out_dir)) if out_dir.exists() else None
    if local or not repo_id:
        return local
    folder = out_dir.with_name("resume")  # outside out_dir, which is uploaded at the end
    snapshot_download(repo_id, allow_patterns="last-checkpoint/*", local_dir=folder, token=token)
    checkpoint = folder / "last-checkpoint"
    return str(checkpoint) if (checkpoint / "trainer_state.json").exists() else None


# ---------------------------------------------------------------- main


def main() -> None:
    """Train the adapter and write its validation scores, before and after."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/train_reranker.yaml"))
    parser.add_argument("--trial", action="store_true", help="Short run on the longest pages; uploads nothing.")
    args = parser.parse_args()

    import torch
    from huggingface_hub import create_repo, get_token
    from peft import LoraConfig, get_peft_model
    from transformers import TrainingArguments, set_seed

    from doc_qa.core.attention import register_sdpa_repeat_kv

    settings, cfg = get_settings(), load_yaml(args.config)
    if args.trial:
        cfg.update(name=f"{cfg['name']}_trial", push_to_hub=False, wandb_project=None)
    gpu = torch.cuda.is_available()
    if torch.cuda.device_count() > 1 and "LOCAL_RANK" not in os.environ:
        raise SystemExit("Several GPUs: start this script with torchrun (see Usage).")
    main_process = int(os.environ.get("RANK", 0)) == 0
    device = f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if gpu else "cpu"
    set_seed(cfg["seed"])

    # Passed explicitly: with HF_HUB_DISABLE_IMPLICIT_TOKEN set, huggingface_hub sends no token otherwise.
    token = get_token()
    if cfg["push_to_hub"] and not token:
        raise SystemExit("Checkpoints go to the Hub: set HF_TOKEN to a token with write access.")
    repo_id = create_repo(cfg["name"], private=True, exist_ok=True, token=token).repo_id if cfg["push_to_hub"] else None

    # 1. Model with LoRA layers, and data.
    register_sdpa_repeat_kv()
    model, tokenizer = load_reranker(cfg["model"], cfg["revision"], cfg["dtype"], device, cfg["attn_implementation"])
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]))
    yes, no = tokenizer.convert_tokens_to_ids("yes"), tokenizer.convert_tokens_to_ids("no")
    data_dir = settings.data_root / cfg["data"]
    train = load_questions(data_dir, "train", cfg["train_negatives"], tokenizer, cfg)
    validation = load_questions(data_dir, "validation", cfg["validation_negatives"], tokenizer, cfg)
    if args.trial:
        for questions in (train, validation):
            questions.sort(key=lambda q: -max(map(len, q["prompts"])))
        train, validation = train[: TRIAL_STEPS * cfg["questions_per_step"]], validation[:16]

    # 2. Trainer: handles the two GPUs, fp16, the learning rate schedule and the checkpoints.
    work_dir = settings.data_root / "derived" / "training_runs" / cfg["name"]
    training_args = TrainingArguments(
        output_dir=str(work_dir / "checkpoints"),
        num_train_epochs=cfg["epochs"],
        max_steps=TRIAL_STEPS if args.trial else -1,
        per_device_train_batch_size=1,  # one question, so 1 + train_negatives pages
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=max(1, cfg["questions_per_step"] // int(os.environ.get("WORLD_SIZE", 1))),
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=cfg["warmup_share"],  # below 1, it is a share of the steps
        fp16=gpu,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        eval_on_start=True,
        save_steps=cfg["save_steps"],
        save_total_limit=1,
        logging_steps=1 if args.trial else 5,
        logging_nan_inf_filter=False,
        remove_unused_columns=False,
        report_to="none",  # wandb_callback sends the metrics
        seed=cfg["seed"],
        push_to_hub=cfg["push_to_hub"],
        hub_model_id=repo_id,
        hub_token=token,
        hub_strategy="checkpoint",
        hub_private_repo=True,
    )
    callback = wandb_callback(cfg, work_dir) if main_process and cfg["wandb_project"] else None
    languages = [question["language"] for question in validation]
    trainer = ranking_trainer(
        yes, no,
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=lambda questions: collate(questions, tokenizer),
        compute_metrics=lambda p: ranking_metrics(p.predictions, languages),
        callbacks=[callback] if callback else None,
    )

    # 3. Train, then save the adapter and the scores.
    results_dir = settings.results_root / cfg["name"]
    if main_process:
        write_run_info(results_dir, seed=cfg["seed"], extra={
            "model": {"repo": cfg["model"], "revision": cfg["revision"]},
        })
        (results_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    if args.trial:
        trainer.train()
    else:
        trainer.train(resume_from_checkpoint=last_checkpoint(work_dir / "checkpoints", repo_id, token))
    trainer.save_model()
    if cfg["push_to_hub"]:
        trainer.push_to_hub()
    if main_process:
        log = trainer.state.log_history
        validations = [  # the first is before training, the last after the final step
            {k: v for k, v in row.items() if k.startswith(("eval_loss", "eval_mrr", "eval_top1"))}
            for row in log if "eval_loss" in row
        ]
        summary = {
            "train_questions": len(train),
            "validation_questions": len(validation),
            "steps": trainer.state.global_step,
            "before": validations[0],
            "after": validations[-1],
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if gpu else None,
        }
        write_jsonl(results_dir / "log.jsonl", log)
        (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
