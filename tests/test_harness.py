"""
Offline tests of the harness. No model and no network.

Run with:  python -m tests.test_harness
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from strabon.harness.cli import _status
from strabon.harness.errors import HarnessError
from strabon.harness.kinds import load_builtin
from strabon.harness.plan import make_plan
from strabon.harness.project import load
from strabon.harness.runner import apply, failed_gates
from strabon.harness.state import State

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(passed), detail))


def code_of(function) -> str:
    try:
        function()
    except HarnessError as error:
        return error.code
    return "no error"


def main() -> int:
    load_builtin()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        human = root / "human.jsonl"
        teacher = {"kind": "openai", "model": "x", "url": "http://127.0.0.1:9"}

        def project(lr=1e-4, gates=(), extra=None) -> Path:
            body = {"name": "t", "out": str(root / "out"), "defaults": {"teacher": teacher},
                    "stages": {
                        # written in reverse, the references decide the order
                        "dpo": {"kind": "dpo", "with": {"model": "@sft/model", "lr": lr, "data": [
                            "@cai/pairs.jsonl", str(human)]}},
                        "cai": {"kind": "constitutional", "with": {
                            "model": "@sft/model", "prompts": ["@prompts/prompts.jsonl"]}},
                        "sft": {"kind": "sft", "gates": list(gates), "with": {
                            "model": str(root), "data": ["@prompts/prompts.jsonl"]}},
                        "prompts": {"kind": "prompts", "attempts": 1, "minutes": 1,
                                    "with": {"chat": 1, "code": 0}}, **(extra or {})}}
            path = root / "project.json"
            path.write_text(json.dumps(body))
            return path

        first = load(project())
        order = list(first.stages)
        check("references decide the order", order == ["prompts", "sft", "cai", "dpo"], str(order))
        check("the same file gives the same keys",
              [s.key for s in load(project()).stages.values()]
              == [s.key for s in first.stages.values()])

        changed = load(project(lr=2e-4))
        differs = [n for n in order if changed.stages[n].key != first.stages[n].key]
        check("a setting changes only its stage and what follows", differs == ["dpo"], str(differs))
        human.write_text("{}\n")
        differs = [n for n in order if load(project()).stages[n].key != first.stages[n].key]
        check("new human feedback reruns only its readers", differs == ["dpo"], str(differs))
        human.unlink()

        for name, extra, wanted in (
                ("unknown kind", {"a": {"kind": "nope"}}, "bad-project"),
                ("unknown parameter", {"a": {"kind": "sft", "with": {"lrr": 1}}}, "bad-project"),
                ("wrong type", {"a": {"kind": "sft", "with": {"model": 3, "data": []}}},
                 "bad-project"),
                ("unknown reference", {"a": {"kind": "sft", "with": {"model": "@zz", "data": []}}},
                 "bad-project"),
                ("circle", {"a": {"kind": "sft", "with": {"model": "@b", "data": []}},
                            "b": {"kind": "sft", "with": {"model": "@a", "data": []}}}, "cycle")):
            got = code_of(lambda extra=extra: load(project(extra=extra)))
            check(f"refuses: {name}", got == wanted, got)

        state = State(first.out)
        plan = make_plan(first, state)
        check("everything runs the first time", plan["to_run"] == 4)
        for stage in ("prompts",):
            target = first.folder(stage)
            target.mkdir(parents=True)
            (target / "prompts.jsonl").write_text("abc")
            state.put(stage, first.stages[stage].key, "done", outputs={"prompts.jsonl": 3})
        actions = {s["stage"]: s["action"] for s in make_plan(first, state)["steps"]}
        check("a finished stage is kept", actions["prompts"] == "keep" and actions["sft"] == "run")
        (target / "prompts.jsonl").write_text("changed")
        check("a changed result runs again", make_plan(first, state)["steps"][0]["action"] == "run")
        first.folder("sft").mkdir(parents=True)
        (target / "prompts.jsonl").write_text("abc")
        actions = {s["stage"]: s["action"] for s in make_plan(first, state)["steps"]}
        check("a stage that was cut short resumes", actions["sft"] == "resume")

        check("apply needs the plan's id", code_of(lambda: apply(first, "wrong")) == "not-approved")
        remote = load(project(extra={"r": {"kind": "sft", "with": {
            "model": "nobody/absent-model", "data": ["@prompts/prompts.jsonl"]}}}))
        plan = make_plan(remote, state)
        check("a missing model shows up in the plan", plan["downloads"] == ["nobody/absent-model"])
        check("it is not fetched without consent",
              code_of(lambda: apply(remote, plan["id"], echo=lambda _: None)) == "needs-download")

        state.put("prompts", first.stages["prompts"].key, "failed", error="x")
        failing = code_of(lambda: apply(first, make_plan(first, state)["id"], echo=lambda _: None))
        record = state.get("prompts", first.stages["prompts"].key)
        check("a crash is recorded and reported",
              failing == "stage-failed" and record["status"] == "failed", record["error"])

        state.put("prompts", first.stages["prompts"].key, "running")
        check("a run whose process is gone shows as cut",
              _status(first, state)["stages"][0]["status"] == "cut")

        code = "import strabon.align.train as t; from strabon.harness.project import load;" \
               "load('configs/smoke.json')"
        check("a module loaded early does not hide the other kinds",
              subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0)

        gated = load(project(gates=[["improvement", ">=", 0.1]])).stages["sft"]
        check("a gate passes and fails", not failed_gates(gated, {"improvement": 0.2})
              and failed_gates(gated, {"improvement": 0.0}))
        check("a missing or NaN metric fails its gate", failed_gates(gated, {})
              and failed_gates(gated, {"improvement": float("nan")}))

    for config in sorted(Path("configs").glob("*.json")):
        if "stages" in json.loads(config.read_text(encoding="utf-8")):
            check(f"{config} is valid", code_of(lambda config=config: load(config)) == "no error")

    for name, passed, detail in RESULTS:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    failed = sum(not passed for _, passed, _ in RESULTS)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} harness tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
