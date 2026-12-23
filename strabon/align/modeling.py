"""Load, extend, sample from and save models. The only module that knows transformers."""

from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path

import torch

from .losses import IGNORE

# Used when a tokenizer has no chat template of its own.
CHATML = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] "
          "+ '<|im_end|>\n' }}{% endfor %}"
          "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def device() -> str:
    """The best device here. STRABON_DEVICE overrides it, which the tests use."""
    if os.environ.get("STRABON_DEVICE"):
        return os.environ["STRABON_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def dtype_for(name: str) -> torch.dtype:
    # LoRA weights stay in fp32 either way. bf16 halves the memory of the frozen part.
    if name == "bf16" and device() != "cpu":
        return torch.bfloat16
    return torch.float32


def load_tokenizer(path: str):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = CHATML
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(path: str, precision: str = "bf16", rewards: bool = False):
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification
    if rewards:
        model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=dtype_for(precision), num_labels=1)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype_for(precision))
    return model.to(device())


def add_lora(model, rank: int, rewards: bool = False):
    from peft import LoraConfig, TaskType, get_peft_model
    config = LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules="all-linear",
        task_type=TaskType.SEQ_CLS if rewards else TaskType.CAUSAL_LM)
    model = get_peft_model(model, config)
    if device() != "cpu":           # slower, but memory is what runs out first
        model.gradient_checkpointing_enable({"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def save_merged(model, tokenizer, folder: Path) -> None:
    """Fold the LoRA weights in and save a plain model that any tool can load."""
    temporary = folder.with_name(folder.name + ".tmp")
    model.merge_and_unload().save_pretrained(temporary)
    tokenizer.save_pretrained(temporary)
    if folder.exists():         # left by an attempt that stopped after saving
        shutil.rmtree(folder)
    temporary.replace(folder)


def free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def render(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def encode_example(tokenizer, messages: list[dict], answer: str, max_length: int):
    """Token ids and labels. Only the answer and its end token are trained."""
    prompt = tokenizer(render(tokenizer, messages), add_special_tokens=False)["input_ids"]
    reply = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt) + len(reply) > max_length:
        return None             # a cut answer would teach the model to stop mid-sentence
    return prompt + reply, [IGNORE] * len(prompt) + reply


def collate(examples: list[tuple[list[int], list[int]]], pad: int) -> dict:
    """Right-pad to the longest example."""
    width = max(len(ids) for ids, _ in examples)
    ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in examples])
    labels = torch.tensor([t + [IGNORE] * (width - len(t)) for _, t in examples])
    attention = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in examples])
    where = device()
    return {"input_ids": ids.to(where), "attention_mask": attention.to(where),
            "labels": labels.to(where)}


@torch.no_grad()
def sample(model, tokenizer, conversations: list[list[dict]], max_new_tokens: int,
           temperature: float = 0.8, batch_size: int = 8) -> list[tuple[str, bool]]:
    """One reply per conversation, as (text, finished)."""
    was_training = model.training
    model.eval()
    end, replies = tokenizer.eos_token_id, []
    for start in range(0, len(conversations), batch_size):
        prompts = [tokenizer(render(tokenizer, c), add_special_tokens=False)["input_ids"]
                   for c in conversations[start:start + batch_size]]
        width = max(map(len, prompts))
        ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts])
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
        choice = ({"do_sample": True, "temperature": temperature, "top_p": 0.95, "top_k": 50}
                  if temperature > 0 else
                  {"do_sample": False, "temperature": None, "top_p": None, "top_k": None})
        out = model.generate(input_ids=ids.to(device()), attention_mask=mask.to(device()),
                             max_new_tokens=max_new_tokens, eos_token_id=end,
                             pad_token_id=tokenizer.pad_token_id, use_cache=True, **choice)
        for row in out[:, width:].tolist():
            finished = end in row
            row = row[:row.index(end)] if finished else row
            replies.append((tokenizer.decode(row, skip_special_tokens=True).strip(), finished))
    model.train(was_training)
    return replies
