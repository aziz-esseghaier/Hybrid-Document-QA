"""Tests for reranker prompts and batching."""

import numpy as np
import pytest

from doc_qa.retrieval.rerank import PREFIX, SUFFIX, merge_adapter, pair_ids, split_on_error


class CharTokenizer:
    """One token per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def decode(ids):
    return "".join(chr(i) for i in ids)


def test_prompt_follows_the_model_card_format():
    text = decode(pair_ids(CharTokenizer(), "Judge.", "Q?", "page text", 10_000))
    assert text == PREFIX + "<Instruct>: Judge.\n<Query>: Q?\n<Document>: page text" + SUFFIX


def test_long_pages_lose_their_end_but_keep_the_answer_slot():
    ids = pair_ids(CharTokenizer(), "Judge.", "Q?", "x" * 5000, 400)
    text = decode(ids)
    assert len(ids) == 400
    assert text.startswith(PREFIX + "<Instruct>: Judge.\n<Query>: Q?\n<Document>: x")
    assert text.endswith("x" + SUFFIX)  # the model still answers right after the assistant tag


def test_a_batch_that_runs_out_of_memory_is_split_and_keeps_its_order():
    calls, cleanups = [], []

    def forward(batch):
        calls.append(list(batch))
        if len(batch) > 1 and 7 in batch:  # index 7 is too long to share a batch
            raise MemoryError
        return np.array(batch, dtype=float) * 10

    scores = split_on_error([5, 6, 7, 8], forward, MemoryError, lambda: cleanups.append(1))
    assert scores.tolist() == [50, 60, 70, 80]
    assert calls == [[5, 6, 7, 8], [5, 6], [7, 8], [7], [8]]
    assert len(cleanups) == 2


def test_a_single_item_that_runs_out_of_memory_still_fails():
    def forward(batch):
        raise MemoryError

    with pytest.raises(MemoryError):
        split_on_error([3], forward, MemoryError)


@pytest.fixture
def tiny_reranker():
    """Build the same tiny random model at every call."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")

    def build(dtype="float32"):
        torch.manual_seed(0)
        config = transformers.Qwen3Config(
            vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8,
        )
        return transformers.Qwen3ForCausalLM(config).to(getattr(torch, dtype)).eval()

    return build


def save_adapter(model, folder, trained):
    import torch
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=4, target_modules=["q_proj", "down_proj"]))
    if trained:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.normal_()  # large, so the adapter clearly changes the scores
    model.save_pretrained(folder)
    return model.eval()


@pytest.mark.parametrize("dtype, tolerance", [("float32", 1e-5), ("float16", 2e-2)])
def test_merged_adapter_gives_the_scores_of_the_trained_model(tiny_reranker, tmp_path, dtype, tolerance):
    import torch

    ids = torch.arange(1, 21).view(2, 10)
    trained = save_adapter(tiny_reranker(dtype), tmp_path, trained=True)
    merged = merge_adapter(tiny_reranker(dtype), str(tmp_path))
    with torch.inference_mode():
        base, expected, got = (m(input_ids=ids).logits.float() for m in (tiny_reranker(dtype), trained, merged))
    assert not any("lora" in name for name, _ in merged.named_parameters())
    assert {p.dtype for p in merged.parameters()} == {getattr(torch, dtype)}
    assert (got - expected).abs().max() < tolerance
    assert (got - base).abs().max() > 5 * tolerance


def test_an_adapter_that_changes_nothing_is_refused(tiny_reranker, tmp_path):
    save_adapter(tiny_reranker(), tmp_path, trained=False)
    with pytest.raises(ValueError, match="not loaded completely"):
        merge_adapter(tiny_reranker(), str(tmp_path))
