"""
Offline tests of the pretraining loop on a few hundred random tokens.

Run with:  python -m tests.test_train
"""

from __future__ import annotations

import contextlib
import io
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from strabon import train as training
from strabon.config import ModelConfig, TrainConfig
from strabon.data import BinaryLoader
from strabon.sample import load_checkpoint

RESULTS: list[tuple[str, bool, str]] = []
MODEL = ModelConfig(vocab_size=32, n_layer=1, n_head=2, d_model=16, d_ff=32, context=8)


def check(name: str, passed: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(passed), detail))


def run(root: Path, out: str, resume: str | None = None, minutes=None, **settings):
    options = dict(data_dir=str(root), out_dir=str(root / out), batch_size=2, grad_accum=2,
                   warmup_steps=2, total_steps=8, eval_every=100, eval_steps=2, save_every=100,
                   log_every=100, compile=False, precision="fp32")
    config = TrainConfig(**{**options, **settings})
    with contextlib.redirect_stdout(io.StringIO()) as log:
        model = training.train(MODEL, config, minutes=minutes, resume=resume)
    return model, config, log.getvalue()


def main() -> int:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        np.arange(9, dtype=np.uint16).tofile(root / "short.bin")
        loader = BinaryLoader(root / "short.bin", 8, 4)
        x, y = loader.next_batch("cpu")
        check("a file of exactly one window can be read", x.shape == (4, 8))
        check("the last token is used as a target", bool((y == 8).any()))
        loader.reset()
        check("reset repeats the same batches", torch.equal(loader.next_batch("cpu")[0], x))

        rng = np.random.default_rng(0)
        for name in ("train", "val"):
            rng.integers(0, 32, 400, dtype=np.uint16).tofile(root / f"{name}.bin")

        model, _, _ = run(root, "a")
        loaded, _, checkpoint = load_checkpoint(root / "a" / "best.pt", "cpu")
        check("a short run still leaves a best.pt that sample.py can load",
              torch.equal(loaded.norm_out.weight, model.norm_out.weight.cpu()))

        # Same schedule, cut after four steps by the periodic save.
        whole, _, _ = run(root, "whole", save_every=4)
        real, cut = training._save, []

        def save_then_crash(path, *args):
            real(path, *args)
            if path.name == "last.pt" and not cut:
                cut.append(path)
                raise KeyboardInterrupt

        training._save = save_then_crash
        with contextlib.suppress(KeyboardInterrupt):
            run(root, "cut", save_every=4)
        training._save = real
        start = torch.load(cut[0], map_location="cpu", weights_only=True)
        resumed, _, _ = run(root, "cut", resume=str(cut[0]), save_every=4)
        check("resuming continues after the saved step", start["step"] == 4)
        check("resuming restores the optimiser and the data order",
              bool(start["optimizer"]["state"]) and "state" in start["loader"])
        check("a resumed run ends with the same weights as a whole one", all(
            torch.allclose(a, b, atol=1e-5)
            for a, b in zip(whole.parameters(), resumed.parameters(), strict=True)))

        best = torch.load(root / "a" / "best.pt", map_location="cpu", weights_only=True)
        best["best_val"] = -1.0         # nothing can beat this
        torch.save(best, root / "a" / "unbeatable.pt")
        before = (root / "a" / "best.pt").read_bytes()
        run(root, "a", resume=str(root / "a" / "unbeatable.pt"), total_steps=12, eval_every=2)
        check("resuming never replaces a better best.pt",
              (root / "a" / "best.pt").read_bytes() == before)

        torch.manual_seed(0)
        model = training.Strabon(MODEL)
        optimizer = model.configure_optimizer(0.1, 1e-3, (0.9, 0.95), "cpu")
        weights = [p.detach().clone() for p in model.parameters()]
        training._benchmark_step_time(
            model, BinaryLoader(root / "train.bin", 8, 2), optimizer,
            torch.amp.GradScaler("cuda", enabled=False), contextlib.nullcontext(), "cpu",
            TrainConfig(grad_accum=1), 2)
        check("the benchmark changes neither weights nor optimiser state",
              not optimizer.state_dict()["state"]
              and all(torch.equal(a, b) for a, b in zip(weights, model.parameters(), strict=True)))

        wheel = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
        check("a GPU check accepts cards the wheel covers without naming them",
              training.kernels_available(8, 9, wheel) and training.kernels_available(7, 5, wheel)
              and training.kernels_available(12, 0, wheel + ["compute_90"]))
        check("a GPU check refuses cards the wheel cannot run",
              not training.kernels_available(12, 0, wheel)
              and not training.kernels_available(3, 7, wheel))

        schedule = TrainConfig(lr=1.0, warmup_steps=10, total_steps=100)
        check("the schedule warms up, peaks and decays to its floor",
              math.isclose(training.learning_rate(9, schedule), 1.0)
              and math.isclose(training.learning_rate(100, schedule), schedule.min_lr_ratio))

    for name, passed, detail in RESULTS:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    failed = sum(not passed for _, passed, _ in RESULTS)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} training tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
