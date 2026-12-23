"""
Offline tests of the post-training parts: losses, code runner, records, rules
and resuming.

Run with:  python -m tests.test_align
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import torch

from strabon.align import losses, quality
from strabon.align.codebox import run_tests
from strabon.align.evaluate import choose, wilson
from strabon.align.generate import is_narration
from strabon.align.records import Writer, assign_splits, read
from tests.tiny import ANSWER, start_teacher

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(passed), detail))


def close(a, b, tolerance=1e-5) -> bool:
    return abs(float(a) - float(b)) < tolerance


def test_losses() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    labels = torch.tensor([[-100, -100, 3, 4, 1], [-100, 2, 5, -100, -100]])
    logp = torch.log_softmax(logits, -1)
    by_hand = -(logp[0, 1, 3] + logp[0, 2, 4] + logp[0, 3, 1] + logp[1, 0, 2] + logp[1, 1, 5]) / 5
    check("sft loss matches a hand calculation", close(losses.sft_loss(logits, labels), by_hand))

    other = torch.randn(2, 5, 7)
    for beta in (0.0, 0.5, 1.0):
        same = losses.distill_loss(logits, logits, labels, beta)
        apart = losses.distill_loss(logits, other, labels, beta)
        check(f"distillation is zero only for equal models, beta {beta}",
              close(same, 0) and apart > 0.01, f"{float(apart):.3f}")
    keep = labels[:, 1:] != -100
    s, t = logp[:, :-1][keep], torch.log_softmax(other, -1)[:, :-1][keep]
    check("beta 0 is KL(teacher || student)", close(
        losses.distill_loss(logits, other, labels, 0.0), (t.exp() * (t - s)).sum(-1).mean()))
    check("beta 1 is KL(student || teacher)", close(
        losses.distill_loss(logits, other, labels, 1.0), (s.exp() * (s - t)).sum(-1).mean()))

    zero = torch.zeros(3)
    loss, _ = losses.dpo_loss(zero, zero, zero, zero)
    check("dpo starts at ln 2", close(loss, math.log(2)))
    chosen = torch.zeros(3, requires_grad=True)
    rejected = torch.zeros(3, requires_grad=True)
    losses.dpo_loss(chosen, rejected, zero, zero)[0].backward()
    check("dpo raises the chosen and lowers the rejected answer",
          (chosen.grad < 0).all() and (rejected.grad > 0).all())
    check("the reward loss counts correct pairs", close(losses.reward_loss(
        torch.tensor([2.0, 0.0]), torch.tensor([1.0, 1.0]))[1], 0.5))

    advantages = losses.group_advantages(torch.tensor([1.0, 0.0, 5.0, 5.0]), 2)
    check("advantages are relative to the group", advantages[0] > 0 > advantages[1]
          and close(advantages[2], 0) and close(advantages[3], 0))
    logp = torch.full((2, 3), -1.0, requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    loss, kl = losses.grpo_loss(logp, logp.detach(), logp.detach(), mask, torch.tensor([1.0, -1.0]))
    loss.backward()
    check("grpo reinforces the better answer only where it is real",
          (logp.grad[0, :2] < 0).all() and logp.grad[0, 2] == 0 and (logp.grad[1] > 0).all())
    check("the kl estimate is zero at the reference and positive elsewhere", close(kl, 0)
          and losses.grpo_loss(logp, logp.detach(), logp.detach() + 0.5, mask,
                               torch.zeros(2))[1] > 0)


def test_codebox() -> None:
    good = "def f(x):\n    return x + 1"
    passing = run_tests(good, ["assert f(1) == 2", "assert f(2) == 3"])
    check("correct code passes", passing["passed"] == 2)
    check("wrong code fails", run_tests(good, ["assert f(1) == 5"])["passed"] == 0)
    check("one failing test does not hide the others",
          run_tests(good, ["assert f(1) == 5", "assert f(1) == 2"])["passed"] == 1)
    check("leaving early earns nothing",
          run_tests("import os\nos._exit(0)", ["assert f(1) == 2"])["passed"] == 0)
    check("printing a result earns nothing",
          run_tests('print({"passed": 1})\nraise SystemExit', ["assert f(1) == 2"])["passed"] == 0)
    started = time.time()
    check("an endless loop is stopped",
          run_tests("while True: pass", ["assert True"], seconds=1)["passed"] == 0
          and time.time() - started < 12, f"{time.time() - started:.1f}s")
    target = Path.home() / ".strabon-codebox-probe"
    run_tests(f"open({str(target)!r}, 'w').write('x')", ["assert True"])
    escaped = target.exists()
    if escaped:
        target.unlink()
    import shutil
    import sys
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        check("code cannot write to the home folder", not escaped)
        network = "import socket\nsocket.create_connection(('127.0.0.1', PORT), 2)\nok = 1"
        server, _ = start_teacher()
        result = run_tests(network.replace("PORT", str(server.server_port)), ["assert ok == 1"])
        server.shutdown()
        check("code cannot reach the network", result["passed"] == 0, result["error"])


def test_records_and_quality(root: Path) -> None:
    path = root / "torn.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c", "te')
    with Writer(path) as out:
        out.add({"id": "d"})
    check("a torn last line is dropped on resume", [r["id"] for r in read(path)] == ["a", "b", "d"])
    rows = [{"id": str(i), "kind": k} for i in range(20) for k in ("chat", "code")]
    again = [dict(r) for r in rows[::-1]]
    assign_splits(rows)
    assign_splits(again)
    check("the split does not depend on order", {(r["id"], r["kind"], r["split"]) for r in rows}
          == {(r["id"], r["kind"], r["split"]) for r in again})
    check("the quality rules accept a good answer", quality.problem(ANSWER) == "",
          quality.problem(ANSWER))
    for name, text in (("leaked reasoning", "Okay, I need to think. " + ANSWER),
                       ("English",
                        "This answer is written in English and it is quite long indeed."),
                       ("an open code block", ANSWER + "\n```python\nx = 1"),
                       ("repetition", "bu cümle sürekli olarak kendini yine tekrar ediyor " * 6)):
        check(f"the quality rules refuse {name}", quality.problem(text) != "")
    only_code = "```python\nprint('Merhaba')\n```"
    check("only a coding request may be answered with code alone",
          quality.problem(only_code) != "" and quality.problem(only_code, "code") == "")
    check("the quality rules refuse foreign letters inside Turkish",
          quality.problem(ANSWER + " Biraz ngủye geçmek iyi olur.") == "foreign letters")
    check("python_code takes the longest block",
          quality.python_code("a\n```python\nx\n```\nb\n```python\nlonger = 1\n```")
          == "longer = 1")

    check("a scene about a user is not a user's message",
          is_narration("Bir anne, çocuğuna kırık bir bacağı varsa ne yapacağını anlatmak istiyor.")
          and not is_narration("Bir haftalık tatil planı yapmak istiyorum, yardım eder misin?")
          and not is_narration("Bir arkadaşım sürekli geç kalıyor, ona ne söylemeliyim?"))

    low, high = wilson(5, 10)
    check("the interval holds the share and stays in range", 0 <= low < 0.5 < high <= 1)
    board = {"sft": {"code": 0.5, "score": 0.5}, "dpo": {"code": 0.4, "score": 0.7},
             "grpo": {"code": 0.5, "score": 0.6}}
    check("style cannot pay for lost coding ability", choose(board, "sft") == "grpo")


def test_resume(root: Path) -> None:
    """A run cut in the middle ends with the same weights as one that was not."""
    from types import SimpleNamespace

    from strabon.align.train import fit

    def session(folder: Path, stop_at: int | None):
        folder.mkdir(exist_ok=True)
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 1)
        done = [0]

        def loss(i):
            done[0] += 1
            return (model(torch.randn(8, 4)) - 1).pow(2).mean(), {}

        ctx = SimpleNamespace(folder=folder, p=SimpleNamespace(lr=0.05, seed=1),
                              out_of_time=lambda: stop_at is not None and done[0] >= stop_at)
        fit(ctx, model, 20, loss, 1)
        return model.weight.detach().clone()

    whole = session(root / "whole", None)
    session(root / "cut", 7)
    check("a resumed run equals an uninterrupted one",
          torch.allclose(whole, session(root / "cut", None)))


def main() -> int:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        test_losses()
        test_codebox()
        test_records_and_quality(root)
        test_resume(root)
    for name, passed, detail in RESULTS:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    failed = sum(not passed for _, passed, _ in RESULTS)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} alignment tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
