"""
Training stages: supervised, logit distillation, reward model, DPO and GRPO.

All of them train LoRA weights with one shared loop. The loop saves its state,
so a stage that is cut short continues from the last checkpoint. The batch of
a step depends only on the seed and the step number, so a resumed run sees the
data it would have seen.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch

from strabon.harness.kinds import Param, kind

from . import losses, modeling, quality
from .codebox import pass_rate
from .records import read

_COMMON = {
    "model": Param("model", help="where training starts"),
    "epochs": Param("float", 2.0), "batch": Param("int", 4), "accumulate": Param("int", 2),
    "lr": Param("float", 1e-4), "rank": Param("int", 16, "LoRA rank"),
    "max_length": Param("int", 1024, "longer examples are skipped"),
    "precision": Param("str", "bf16", "bf16 or fp32"), "seed": Param("int", 1337),
}


def _common(**changes) -> dict[str, Param]:
    params = dict(_COMMON)
    for name, default in changes.items():
        params[name] = Param(params[name].type, default, params[name].help)
    return params


def _split(records: list, seed: int, share: float = 0.1) -> tuple[list, list]:
    """Hold some records out to measure on. Records of one prompt stay together."""
    prompts = sorted({r["id"].split("-")[0] for r in records})
    random.Random(seed).shuffle(prompts)
    held = set(prompts[:max(1, round(len(prompts) * share))]) if len(prompts) > 1 else set()
    return ([r for r in records if r["id"].split("-")[0] not in held],
            [r for r in records if r["id"].split("-")[0] in held])


def _steps(ctx, examples: int) -> int:
    per_step = ctx.p.batch * ctx.p.accumulate
    return max(1, math.ceil(examples * ctx.p.epochs / per_step))


def _pick(items: list, seed: int, micro_step: int, size: int) -> list:
    """The batch of a micro step, walking through a fresh shuffle each epoch."""
    batch, position = [], micro_step * size
    while len(batch) < min(size, len(items)):
        epoch, offset = divmod(position, len(items))
        order = random.Random(f"{seed}-{epoch}").sample(range(len(items)), len(items))
        batch.append(items[order[offset]])
        position += 1
    return batch


def fit(ctx, model, steps: int, step_loss, accumulate: int, save_every: int = 100) -> dict:
    """Run `step_loss(micro_step) -> (loss, numbers)` for `steps` optimiser steps."""
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=ctx.p.lr, betas=(0.9, 0.99), weight_decay=0.0)
    path, first = ctx.folder / "checkpoint.pt", 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for weight, value in zip(weights, saved["weights"], strict=True):
                weight.copy_(value)
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["step"]
        print(f"resuming at step {first}")

    def save(step: int) -> None:
        temporary = path.with_suffix(".tmp")
        torch.save({"weights": [w.detach().cpu() for w in weights],
                    "optimizer": optimizer.state_dict(), "step": step}, temporary)
        temporary.replace(path)

    warmup, step, saved_at = max(1, steps // 20), first, time.time()
    model.train()
    while step < steps and not ctx.out_of_time():
        scale = min(1.0, (step + 1) / warmup) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for group in optimizer.param_groups:
            group["lr"] = ctx.p.lr * scale
        totals: dict[str, float] = {}
        for micro in range(accumulate):
            torch.manual_seed(ctx.p.seed * 100_003 + step * accumulate + micro)
            loss, numbers = step_loss(step * accumulate + micro)
            (loss / accumulate).backward()
            for name, value in {"loss": loss, **numbers}.items():
                totals[name] = totals.get(name, 0.0) + float(
                    value.detach() if torch.is_tensor(value) else value) / accumulate
        norm = torch.nn.utils.clip_grad_norm_(weights, 1.0)
        if not math.isfinite(float(norm)):
            raise RuntimeError(f"the gradient is not finite at step {step}, lower the "
                               "learning rate or set precision to fp32")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if modeling.device() == "mps":
            # Every batch has its own length, and Apple's allocator keeps a buffer for each.
            torch.mps.empty_cache()
        if step % max(1, steps // 50) == 0 or step == steps:
            print(f"step {step}/{steps} " + " ".join(f"{k} {v:.4f}" for k, v in totals.items()))
        if step % save_every == 0 or time.time() - saved_at > 600:
            save(step)
            saved_at = time.time()
    if step < steps:
        save(step)
        print(f"time is up after {step} of {steps} steps, finishing with what was learned")
    return {"steps": step, "completed": round(step / steps, 3)}


def _finish(ctx, model, tokenizer) -> None:
    modeling.save_merged(model, tokenizer, ctx.folder / "model")
    (ctx.folder / "checkpoint.pt").unlink(missing_ok=True)


@torch.no_grad()
def _mean(model, function, items: list, size: int) -> float:
    model.eval()
    values = [(float(function(items[i:i + size])), len(items[i:i + size]))
              for i in range(0, len(items), size)]
    model.train()
    return sum(v * n for v, n in values) / max(1, sum(n for _, n in values))


def _forward(model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Logits and labels from the first trained token on.

    The logits are the largest tensor of a step, one value per vocabulary entry
    per position. The positions of the prompt are never trained, so they are not
    computed.
    """
    labels = batch["labels"]
    first = int((labels != losses.IGNORE).any(0).nonzero()[0])
    keep = labels.size(1) - max(0, first - 1)       # the token before predicts the first
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   use_cache=False, logits_to_keep=keep).logits
    return logits, labels[:, -keep:]


def _encode_sft(ctx, tokenizer):
    records = read(*ctx.p.data)
    train, held = _split(records, ctx.p.seed)

    def encode(group):
        found = (modeling.encode_example(tokenizer, r["messages"][:-1],
                                         r["messages"][-1]["content"], ctx.p.max_length)
                 for r in group)
        return [e for e in found if e]

    train, held = encode(train), encode(held)
    print(f"{len(train)} training and {len(held)} held-out examples, "
          f"{len(records) - len(train) - len(held)} too long")
    if not train or not held:
        raise RuntimeError("too few examples fit in max_length, raise it or add data")
    return train, held


# ------------------------------------------------------------------ supervised

@kind("sft", "Supervised fine-tuning on answers. Trains the answer only, never the prompt.",
      {**_common(), "data": Param("data", help="sft.jsonl files")},
      ["model"], ["loss_before", "loss_after", "improvement", "steps", "completed", "examples"])
def sft(ctx) -> dict:
    tokenizer = modeling.load_tokenizer(ctx.p.model)
    train, held = _encode_sft(ctx, tokenizer)
    model = modeling.add_lora(modeling.load_model(ctx.p.model, ctx.p.precision), ctx.p.rank)

    def loss_of(examples):
        batch = modeling.collate(examples, tokenizer.pad_token_id)
        return losses.sft_loss(*_forward(model, batch))

    with model.disable_adapter():
        before = _mean(model, loss_of, held, ctx.p.batch)
    result = fit(ctx, model, _steps(ctx, len(train)),
                 lambda i: (loss_of(_pick(train, ctx.p.seed, i, ctx.p.batch)), {}),
                 ctx.p.accumulate)
    after = _mean(model, loss_of, held, ctx.p.batch)
    _finish(ctx, model, tokenizer)
    return {"loss_before": before, "loss_after": after, "improvement": before - after,
            "examples": len(train), **result}


@kind("logit_distill", "On-policy distillation (GKD): the student matches the teacher's whole "
      "distribution, partly on text it wrote itself. Both must share one tokenizer.",
      {**_common(epochs=1.0, lr=5e-5), "data": Param("data", help="sft.jsonl files"),
       "teacher_model": Param("model", help="a Hugging Face model of the same family"),
       "on_policy": Param("float", 0.5, "share of batches written by the student"),
       "beta": Param("float", 0.5, "0 forward KL, 1 reverse KL"),
       "temperature": Param("float", 1.0), "max_new_tokens": Param("int", 256)},
      ["model"], ["divergence_before", "divergence_after", "improvement", "steps", "completed"])
def logit_distill(ctx) -> dict:
    tokenizer = modeling.load_tokenizer(ctx.p.model)
    other = modeling.load_tokenizer(ctx.p.teacher_model)
    probe = "Çalışkan öğrenci: def topla(a, b): return a + b"
    if tokenizer(probe)["input_ids"] != other(probe)["input_ids"]:
        raise RuntimeError("teacher and student split text differently, use one model family")
    train, held = _encode_sft(ctx, tokenizer)
    teacher = modeling.load_model(ctx.p.teacher_model, ctx.p.precision).eval().requires_grad_(False)
    model = modeling.add_lora(modeling.load_model(ctx.p.model, ctx.p.precision), ctx.p.rank)

    def loss_of(examples):
        batch = modeling.collate(examples, tokenizer.pad_token_id)
        with torch.no_grad():
            target, _ = _forward(teacher, batch)
        logits, labels = _forward(model, batch)
        return losses.distill_loss(logits, target, labels, ctx.p.beta, ctx.p.temperature)

    def step_loss(i):
        examples = _pick(train, ctx.p.seed, i, ctx.p.batch)
        own = random.Random(f"{ctx.p.seed}-own-{i}").random() < ctx.p.on_policy
        if own:
            starts = [ids[:labels.count(losses.IGNORE)] for ids, labels in examples]
            examples = _continue(model, tokenizer, starts, ctx.p.max_new_tokens, 1.0)
        return loss_of(examples), {"own": own}

    before = _mean(model, loss_of, held, ctx.p.batch)
    result = fit(ctx, model, _steps(ctx, len(train)), step_loss, ctx.p.accumulate)
    after = _mean(model, loss_of, held, ctx.p.batch)
    _finish(ctx, model, tokenizer)
    return {"divergence_before": before, "divergence_after": after,
            "improvement": before - after, **result}


@torch.no_grad()
def _continue(model, tokenizer, prompts: list[list[int]], max_new_tokens: int, temperature: float):
    """Sample a reply to each tokenised prompt. Returns (ids, labels) examples."""
    model.eval()
    pad, end = tokenizer.pad_token_id, tokenizer.eos_token_id
    width, where = max(map(len, prompts)), modeling.device()
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=where)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=where)
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                         do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                         eos_token_id=end, pad_token_id=pad, use_cache=True)
    model.train()
    examples = []
    for prompt, row in zip(prompts, out[:, width:].tolist(), strict=True):
        if end in row:
            row = row[:row.index(end) + 1]
        examples.append((prompt + row, [losses.IGNORE] * len(prompt) + row))
    return examples


# ----------------------------------------------------------------- preferences

def _encode_pairs(ctx, tokenizer):
    paths = [p for p in ctx.p.data if Path(p).exists()]
    for missing in set(ctx.p.data) - set(paths):
        print(f"no {missing} yet, continuing without it")
    train, held = _split(read(*paths), ctx.p.seed)

    def encode(group):
        found = ([modeling.encode_example(tokenizer, r["messages"], r[side], ctx.p.max_length)
                  for side in ("chosen", "rejected")] for r in group)
        return [pair for pair in found if all(pair)]

    train, held = encode(train), encode(held)
    print(f"{len(train)} training and {len(held)} held-out pairs")
    if not train or not held:
        raise RuntimeError("too few preference pairs, give ai_feedback more prompts or samples")
    return train, held


@kind("reward", "A reward model trained on preference pairs. It scores chat answers for GRPO.",
      {**_common(), "data": Param("data", help="pairs.jsonl files, human ones included")},
      ["model"], ["accuracy", "loss", "steps", "completed", "pairs"])
def reward(ctx) -> dict:
    tokenizer = modeling.load_tokenizer(ctx.p.model)
    train, held = _encode_pairs(ctx, tokenizer)
    # The value head is new, so its start must not depend on the process.
    torch.manual_seed(ctx.p.seed)
    base = modeling.load_model(ctx.p.model, ctx.p.precision, rewards=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    model = modeling.add_lora(base, ctx.p.rank, rewards=True)

    def scores(pairs):
        flat = [pair[0] for pair in pairs] + [pair[1] for pair in pairs]
        return reward_scores(model, modeling.collate(flat, tokenizer.pad_token_id)).chunk(2)

    def step_loss(i):
        loss, accuracy = losses.reward_loss(*scores(_pick(train, ctx.p.seed, i, ctx.p.batch)))
        return loss, {"accuracy": accuracy}

    result = fit(ctx, model, _steps(ctx, len(train)), step_loss, ctx.p.accumulate)
    loss = _mean(model, lambda b: losses.reward_loss(*scores(b))[0], held, ctx.p.batch)
    accuracy = _mean(model, lambda b: losses.reward_loss(*scores(b))[1], held, ctx.p.batch)
    _finish(ctx, model, tokenizer)
    return {"accuracy": accuracy, "loss": loss, "pairs": len(train), **result}


def reward_scores(model, batch: dict) -> torch.Tensor:
    """
    The score at the last real token of each sequence.

    transformers finds that token by looking for the padding id, which goes wrong
    when padding and end-of-text share an id. So it is taken from the mask here.
    """
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    body = getattr(inner, inner.base_model_prefix)
    hidden = body(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                  use_cache=False).last_hidden_state
    last = batch["attention_mask"].sum(1) - 1
    chosen = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
    return inner.score(chosen).squeeze(-1).float()


@kind("dpo", "Direct preference optimisation on preference pairs. The starting model is the "
      "reference.",
      {**_common(epochs=1.0, lr=2e-5), "data": Param("data", help="pairs.jsonl files"),
       "beta": Param("float", 0.1, "how closely to stay to the reference"),
       "label_smoothing": Param("float", 0.1, "assumed share of wrong labels")},
      ["model"], ["accuracy", "loss", "steps", "completed", "pairs"])
def dpo(ctx) -> dict:
    tokenizer = modeling.load_tokenizer(ctx.p.model)
    train, held = _encode_pairs(ctx, tokenizer)
    model = modeling.add_lora(modeling.load_model(ctx.p.model, ctx.p.precision), ctx.p.rank)

    def summed(batch):
        logp, mask = losses.token_logprobs(*_forward(model, batch))
        return (logp * mask).sum(1).chunk(2)

    def loss_of(pairs):
        flat = [pair[0] for pair in pairs] + [pair[1] for pair in pairs]
        batch = modeling.collate(flat, tokenizer.pad_token_id)
        with torch.no_grad(), model.disable_adapter():
            ref_chosen, ref_rejected = summed(batch)
        chosen, rejected = summed(batch)
        return losses.dpo_loss(chosen, rejected, ref_chosen, ref_rejected,
                               ctx.p.beta, ctx.p.label_smoothing)

    def step_loss(i):
        loss, accuracy = loss_of(_pick(train, ctx.p.seed, i, ctx.p.batch))
        return loss, {"accuracy": accuracy}

    result = fit(ctx, model, _steps(ctx, len(train)), step_loss, ctx.p.accumulate)
    loss = _mean(model, lambda b: loss_of(b)[0], held, ctx.p.batch)
    accuracy = _mean(model, lambda b: loss_of(b)[1], held, ctx.p.batch)
    _finish(ctx, model, tokenizer)
    return {"accuracy": accuracy, "loss": loss, "pairs": len(train), **result}


# ---------------------------------------------------------------- reinforcement

@kind("grpo", "Reinforcement learning (GRPO). Code is rewarded by its tests, chat by the reward "
      "model. Each step samples a group of answers and reinforces the better ones.",
      {**_common(lr=1e-5, batch=2, accumulate=2), "prompts": Param("data"),
       "reward_model": Param("model"), "steps": Param("int", 200),
       "group": Param("int", 4, "answers per prompt"),
       "max_new_tokens": Param("int", 400), "temperature": Param("float", 1.0),
       "kl_weight": Param("float", 0.05, "how closely to stay to the reference")},
      ["model"], ["reward_first", "reward_last", "kl", "steps", "completed"], version=2)
def grpo(ctx) -> dict:
    tokenizer = modeling.load_tokenizer(ctx.p.model)
    prompts = [r for r in read(*ctx.p.prompts) if r["split"] == "train"]
    judge_tokenizer = modeling.load_tokenizer(ctx.p.reward_model)
    judge = modeling.load_model(ctx.p.reward_model, ctx.p.precision, rewards=True)
    judge.eval().requires_grad_(False)
    model = modeling.add_lora(modeling.load_model(ctx.p.model, ctx.p.precision), ctx.p.rank)
    history: list[tuple[float, float]] = []

    @torch.no_grad()
    def rewards_of(record: dict, texts: list[str], finished: list[bool]) -> list[float]:
        if record["kind"] == "code":
            values = [pass_rate(quality.python_code(t), record["tests"]) for t in texts]
        else:
            encoded = [modeling.encode_example(judge_tokenizer, record["messages"], t, 10 ** 9)
                       for t in texts]
            batch = modeling.collate(encoded, judge_tokenizer.pad_token_id)
            values = torch.sigmoid(reward_scores(judge, batch)).tolist()
        # Broken answers get nothing, whatever a learned judge thinks of them.
        return [0.0 if not done or quality.problem(text, record["kind"]) else value
                for value, text, done in zip(values, texts, finished, strict=True)]

    def step_loss(i):
        chosen = _pick(prompts, ctx.p.seed, i, ctx.p.batch)
        starts = [tokenizer(modeling.render(tokenizer, r["messages"]),
                            add_special_tokens=False)["input_ids"] for r in chosen]
        examples = _continue(model, tokenizer, [s for s in starts for _ in range(ctx.p.group)],
                             ctx.p.max_new_tokens, ctx.p.temperature)
        values = []
        for n, record in enumerate(chosen):
            mine = [e[0][len(starts[n]):] for e in examples[n * ctx.p.group:(n + 1) * ctx.p.group]]
            finished = [m[-1:] == [tokenizer.eos_token_id] for m in mine]
            values += rewards_of(record, tokenizer.batch_decode(mine, skip_special_tokens=True),
                                 finished)
        batch = modeling.collate(examples, tokenizer.pad_token_id)
        advantages = losses.group_advantages(
            torch.tensor(values, device=modeling.device()), ctx.p.group)
        with torch.no_grad(), model.disable_adapter():
            reference, _ = losses.token_logprobs(*_forward(model, batch))
        logp, mask = losses.token_logprobs(*_forward(model, batch))
        loss, kl = losses.grpo_loss(logp, logp.detach(), reference, mask, advantages,
                                    kl_weight=ctx.p.kl_weight)
        mean = sum(values) / len(values)
        history.append((mean, float(kl)))
        return loss, {"reward": mean, "kl": kl}

    result = fit(ctx, model, ctx.p.steps, step_loss, ctx.p.accumulate, save_every=20)
    _finish(ctx, model, tokenizer)
    part = max(1, len(history) // 5)

    def average(rows, column):
        return sum(r[column] for r in rows) / max(1, len(rows))

    return {"reward_first": average(history[:part], 0), "reward_last": average(history[-part:], 0),
            "kl": average(history[-part:], 1), **result}
