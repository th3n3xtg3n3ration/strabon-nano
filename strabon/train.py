"""
Training loop.

The distinguishing feature is --minutes: the script first benchmarks a handful
of steps, derives the total step count from the measured step time, and fits
the cosine learning-rate schedule to exactly that budget. A one-hour run then
really takes one hour and the schedule is never cut short.

Hardware handling is automatic:
  Ampere and newer (A100, RTX 30/40, L4)  bf16, no gradient scaler needed
  Turing and older (T4, P100, RTX 20)     fp16 with a gradient scaler
  Apple GPU (MPS)                         fp32, small presets
  no GPU                                  fp32 on CPU, smoke tests only
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import ModelConfig, TrainConfig, load_config
from .data import BinaryLoader
from .model import Strabon


def kernels_available(major: int, minor: int, built_for: list[str]) -> bool:
    """
    Whether a PyTorch build listing `built_for` runs on a card of this capability.

    Code built for sm_XY also runs on sm_XZ with Z >= Y, so an L4 or RTX 4090
    (sm_89) runs the sm_86 kernels of a wheel that never lists sm_89. A
    compute_XY entry is PTX, which the driver compiles for any newer card.
    """
    for entry in built_for:
        kind, _, number = entry.partition("_")
        if not number.isdigit():
            continue
        built = (int(number[:-1]), int(number[-1]))
        if kind == "sm" and built[0] == major and built[1] <= minor:
            return True
        if kind == "compute" and built <= (major, minor):
            return True
    return False


def setup_device(requested_precision: str):
    if torch.cuda.is_available():
        device, name = "cuda", torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        arch, built_for = f"sm_{major}{minor}", torch.cuda.get_arch_list()

        # A PyTorch wheel ships kernels only for the architectures it was
        # compiled against. On an unlisted card every CUDA op dies with
        # "no kernel image is available for execution on the device", but only
        # at the first launch, which can be far into a run. Fail early here.
        if built_for and not kernels_available(major, minor, built_for):
            raise SystemExit(
                f"[env] {name} is compute capability {arch}; this PyTorch build "
                f"only carries kernels for {' '.join(built_for)}.\n"
                f"      Kaggle: Settings > Accelerator > GPU T4 x2 ({arch}).\n"
                f"      Elsewhere: install a wheel compiled for {arch}."
            )

        # Runtime checks can report True on pre-Ampere cards, but hardware bf16
        # tensor cores start at sm_80.
        has_bf16 = major >= 8
    elif torch.backends.mps.is_available():
        device, name, has_bf16 = "mps", "Apple GPU", False
    else:
        device, name, has_bf16 = "cpu", "CPU", False

    if device != "cuda":
        precision = "fp32"
    elif requested_precision == "bf16" and not has_bf16:
        precision = "fp16"
        print(f"[env] {name} has no bf16 support, falling back to fp16", flush=True)
    else:
        precision = requested_precision

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    autocast = (nullcontext() if device != "cuda"
                else torch.autocast(device_type="cuda", dtype=dtype))
    print(f"[env] device={name} precision={precision}", flush=True)
    return device, precision, autocast


def learning_rate(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay to lr * min_lr_ratio."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.total_steps:
        return cfg.lr * cfg.min_lr_ratio
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * cfg.min_lr_ratio + cosine * cfg.lr * (1 - cfg.min_lr_ratio)


@torch.no_grad()
def evaluate(model, loader, device: str, autocast, steps: int) -> float:
    model.eval()
    loader.reset()          # the same batches every time, so losses can be compared
    total = 0.0
    for _ in range(steps):
        x, y = loader.next_batch(device)
        with autocast:
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / steps


def _benchmark_step_time(model, loader, optimizer, scaler, autocast,
                         device: str, cfg: TrainConfig, steps: int) -> float:
    """
    Measure seconds per optimiser step.

    The learning rate is forced to zero for the duration. Otherwise these steps
    would run at full learning rate before warmup and damage the model -
    measuring must not disturb what it measures.
    """
    saved = [group["lr"] for group in optimizer.param_groups]
    # The moment estimates change even at zero learning rate, so keep them too.
    saved_state = copy.deepcopy(optimizer.state_dict())
    for group in optimizer.param_groups:
        group["lr"] = 0.0

    model.train()
    x, y = loader.next_batch(device)
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.time()

    for _ in range(steps):
        for _ in range(cfg.grad_accum):
            with autocast:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum
            x, y = loader.next_batch(device)
            scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - started

    optimizer.load_state_dict(saved_state)
    for group, lr in zip(optimizer.param_groups, saved, strict=True):
        group["lr"] = lr
    return elapsed / steps


def _save(path: Path, model, optimizer, step: int,
          model_cfg: ModelConfig, train_cfg: TrainConfig, val_loss: float,
          best_val: float, scaler, data_state: dict) -> None:
    # Written beside the target and moved over it, so a crash never leaves half a file.
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "model_config": asdict(model_cfg),
        "train_config": asdict(train_cfg),
        "val_loss": val_loss,
        "best_val": best_val,
        "scaler": scaler.state_dict(),
        "loader": data_state,
    }, temporary)
    temporary.replace(path)
    print(f"  >> saved {path}", flush=True)


def train(model_cfg: ModelConfig, cfg: TrainConfig,
          minutes: float | None = None, resume: str | None = None):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device, precision, autocast = setup_device(cfg.precision)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data
    data_dir = Path(cfg.data_dir)
    meta_path = data_dir / "meta.json"
    data_dtype = (json.loads(meta_path.read_text())["dtype"]
                  if meta_path.exists() else "uint16")
    train_loader = BinaryLoader(data_dir / "train.bin", model_cfg.context,
                                cfg.batch_size, data_dtype, seed=cfg.seed)
    val_path = data_dir / "val.bin"
    val_loader = (BinaryLoader(val_path, model_cfg.context, cfg.batch_size,
                               data_dtype, seed=cfg.seed + 1)
                  if val_path.exists() and val_path.stat().st_size > 0 else None)
    message = f"[data] train {len(train_loader) / 1e6:.1f}M tokens"
    if val_loader:
        message += f", val {len(val_loader) / 1e6:.2f}M tokens"
    print(message, flush=True)

    # ---- model
    model = Strabon(model_cfg).to(device)
    print(f"[model] {model_cfg.summary()}", flush=True)

    optimizer = model.configure_optimizer(cfg.weight_decay, cfg.lr,
                                          (cfg.beta1, cfg.beta2), device)
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))

    start_step, best_val = 0, float("inf")
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"] + 1
        # Checkpoints from before these fields existed can still be resumed.
        best_val = checkpoint.get("best_val", checkpoint.get("val_loss", best_val))
        if math.isnan(best_val):
            best_val = float("inf")
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        if checkpoint.get("loader"):
            train_loader.rng.bit_generator.state = checkpoint["loader"]
        print(f"[resume] continuing from step {start_step}", flush=True)

    raw_model = model
    if cfg.compile and device == "cuda" and hasattr(torch, "compile"):
        print("[model] torch.compile is running, the first steps will be slow", flush=True)
        model = torch.compile(model)

    tokens_per_step = cfg.tokens_per_step(model_cfg.context)

    # ---- turn a wall-clock budget into a step count
    if minutes:
        print(f"[budget] benchmarking for a {minutes:.0f} minute run", flush=True)
        _benchmark_step_time(model, train_loader, optimizer, scaler, autocast,
                             device, cfg, steps=12)   # warmup, discarded
        step_time = _benchmark_step_time(model, train_loader, optimizer, scaler,
                                         autocast, device, cfg, steps=15)
        overhead = 0.93                                # leave room for eval and saves
        budget_steps = max(50, int(minutes * 60 * overhead / step_time))
        cfg.total_steps = start_step + budget_steps    # a resumed run gets its full budget
        cfg.warmup_steps = max(20, int(0.03 * cfg.total_steps))
        budget_tokens = budget_steps * tokens_per_step
        print(f"[budget] {step_time * 1000:.0f} ms/step -> {budget_steps:,} steps, "
              f"{budget_tokens / 1e6:.0f}M tokens "
              f"({budget_tokens / max(1, raw_model.param_count()):.1f} tokens/param)",
              flush=True)
        optimizer.zero_grad(set_to_none=True)

    (out_dir / "model_config.json").write_text(json.dumps(asdict(model_cfg), indent=2))
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    run = None
    if cfg.wandb_project:
        try:
            import wandb
            run = wandb.init(project=cfg.wandb_project,
                             config={**asdict(model_cfg), **asdict(cfg)})
        except Exception as error:
            print(f"[wandb] disabled: {error}", flush=True)

    # ---- main loop
    print(f"[train] starting {cfg.total_steps:,} steps", flush=True)
    started = time.time()
    # The state from before the batch that is fetched ahead: a resumed run draws it again.
    data_state = train_loader.rng.bit_generator.state
    x, y = train_loader.next_batch(device)

    for step in range(start_step, cfg.total_steps):
        lr = learning_rate(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        step_started = time.time()
        step_loss = 0.0
        for _ in range(cfg.grad_accum):
            with autocast:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum
            step_loss = step_loss + loss.detach()        # the mean over all micro-batches
            data_state = train_loader.rng.bit_generator.state
            x, y = train_loader.next_batch(device)   # prefetch the next micro-batch
            scaler.scale(loss).backward()

        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if step % cfg.log_every == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            step_time = time.time() - step_started
            throughput = tokens_per_step / step_time
            elapsed = time.time() - started
            remaining = (cfg.total_steps - step - 1) * step_time
            print(f"step {step:>6,}/{cfg.total_steps:,} | "
                  f"loss {float(step_loss):.4f} | lr {lr:.2e} | "
                  f"{throughput / 1e3:.0f}K tok/s | "
                  f"{elapsed / 60:.1f}m elapsed, {remaining / 60:.1f}m left", flush=True)
            if run:
                run.log({"loss": float(step_loss), "lr": lr,
                         "tokens_per_second": throughput}, step=step)

        if val_loader and step > 0 and step % cfg.eval_every == 0:
            val_loss = evaluate(model, val_loader, device, autocast, cfg.eval_steps)
            print(f"  >> val loss {val_loss:.4f} "
                  f"(perplexity {math.exp(min(val_loss, 20)):.1f})", flush=True)
            if run:
                run.log({"val_loss": val_loss}, step=step)
            if val_loss < best_val:
                best_val = val_loss
                _save(out_dir / "best.pt", raw_model, optimizer, step,
                      model_cfg, cfg, val_loss, best_val, scaler, data_state)

        if step > 0 and step % cfg.save_every == 0:
            _save(out_dir / "last.pt", raw_model, optimizer, step,
                  model_cfg, cfg, best_val, best_val, scaler, data_state)

    final_val = (evaluate(model, val_loader, device, autocast, cfg.eval_steps)
                 if val_loader else float("nan"))
    # The loop only looks every eval_every steps, so the finished model has not
    # been a candidate for best.pt yet. Without a validation set it is the best.
    final_is_best = not val_loader or final_val < best_val
    best_val = min(best_val, final_val) if val_loader else best_val
    last_step = max(start_step, cfg.total_steps) - 1
    for name in ("last.pt", "best.pt") if final_is_best else ("last.pt",):
        _save(out_dir / name, raw_model, optimizer, last_step,
              model_cfg, cfg, final_val, best_val, scaler, data_state)
    if final_is_best and val_loader:
        print(f"  >> final model is the best (val {final_val:.4f}), best.pt updated", flush=True)

    elapsed = time.time() - started
    print(f"\n[done] {elapsed / 60:.1f} minutes, "
          f"{cfg.total_steps * tokens_per_step / 1e6:.0f}M tokens, "
          f"final val loss {final_val:.4f}", flush=True)
    if run:
        run.finish()
    return raw_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Strabon")
    parser.add_argument("--config", default="nano-10m",
                        help="preset name or path to a JSON config")
    parser.add_argument("--data", default="data/tokenized")
    parser.add_argument("--out", default="out/strabon-nano")
    parser.add_argument("--minutes", type=float, default=None,
                        help="derive the step count from this wall-clock budget")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--wandb", default="")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    model_cfg = load_config(args.config)
    cfg = TrainConfig(data_dir=args.data, out_dir=args.out, precision=args.precision,
                      compile=not args.no_compile, wandb_project=args.wandb)
    if args.steps:
        cfg.total_steps = args.steps
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.grad_accum:
        cfg.grad_accum = args.grad_accum
    if args.lr:
        cfg.lr = args.lr

    train(model_cfg, cfg, minutes=args.minutes, resume=args.resume)


if __name__ == "__main__":
    main()
