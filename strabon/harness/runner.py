"""
Apply a plan: one stage at a time, each in its own process.

A separate process per stage gives back all GPU memory between stages, lets a
time limit be enforced from outside, and turns a crash into a recorded failure
that the next run resumes from.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .errors import HarnessError
from .plan import make_plan, measure_outputs
from .project import OPERATORS, Project, Stage
from .state import State

MIN_FREE_GB = 5          # below this a stage could fill the disk with its model
GRACE_SECONDS = 300      # after its budget, a stage has this long to save and leave


def failed_gates(stage: Stage, metrics: dict) -> list[str]:
    failed = []
    for name, operator, limit in stage.gates:
        value = metrics.get(name)
        # A missing or NaN metric fails: NaN compares false with everything.
        if value is None or not OPERATORS[operator](value, limit):
            failed.append(f"{name} is {value}, wanted {operator} {limit}")
    return failed


def _tail(path: Path, lines: int = 12) -> str:
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def _run_process(project: Project, stage: Stage, folder: Path, online: bool, echo) -> str:
    """Run one attempt. Returns "" on success or the reason it failed."""
    folder.mkdir(parents=True, exist_ok=True)
    log_path, stop = folder / "log.txt", project.out / "STOP"
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               HARNESS_DEADLINE=str(time.time() + stage.minutes * 60))
    if not online:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    command = [sys.executable, "-m", "strabon.harness.worker", str(project.path), stage.name,
               stage.key]
    hard_limit = time.time() + stage.minutes * 60 + GRACE_SECONDS

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {stage.name} {stage.key}\n")
        log.flush()
        position = log_path.stat().st_size
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   start_new_session=True)
        reason = ""
        try:
            while True:
                finished = process.poll() is not None
                with log_path.open(encoding="utf-8", errors="replace") as reader:
                    reader.seek(position)
                    for line in reader.read().splitlines():
                        echo(f"  {stage.name} | {line}")
                    position = reader.tell()
                if finished:
                    break
                if stop.exists():
                    reason = "stopped by `harness stop`"
                elif time.time() > hard_limit:
                    reason = f"passed its limit of {stage.minutes:g} minutes"
                if reason:
                    break
                time.sleep(0.5)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    try:
                        process.wait(60)
                    except subprocess.TimeoutExpired:
                        # The kernel can take minutes to take back GPU memory when the
                        # machine is short of it. The process runs no more code.
                        echo(f"  {stage.name} | killed, the system is still releasing its memory")
    if reason:
        return reason
    return "" if process.returncode == 0 else f"exit code {process.returncode}"


def is_active(project: Project) -> bool:
    """True while some process holds the lock of this project."""
    try:
        with open(project.out / "lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True


def apply(project: Project, approve: str, allow_download: bool = False, echo=print) -> dict:
    state = State(project.out)
    lock = open(project.out / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise HarnessError("busy", f"another run of {project.name} is active",
                           "wait for it, or end it with `harness stop`") from None

    plan = make_plan(project, state)
    if approve != plan["id"]:
        raise HarnessError("not-approved", f"the plan is {plan['id']}, not '{approve}'",
                           f"read `harness plan`, then pass --approve {plan['id']}")
    if plan["downloads"] and not allow_download:
        raise HarnessError("needs-download", "models are missing: " + ", ".join(plan["downloads"]),
                           "add --allow-download if the licence and the size suit you")
    (project.out / "STOP").unlink(missing_ok=True)

    for step in plan["steps"]:
        stage = project.stages[step["stage"]]
        if step["action"] == "keep":
            echo(f"[harness] {stage.name}: kept")
            continue
        free = shutil.disk_usage(project.out).free / 1e9
        if free < MIN_FREE_GB:
            raise HarnessError("disk-full", f"only {free:.1f} GB are free before {stage.name}",
                               "free some space, `harness stale` lists results no longer used, "
                               "then apply again")
        folder = project.folder(stage.name)
        for attempt in range(1, stage.attempts + 1):
            echo(f"[harness] {stage.name}: {step['action']} "
                 f"(attempt {attempt}/{stage.attempts}, at most {stage.minutes:g} min)")
            state.put(stage.name, stage.key, "running", attempt)
            state.event(stage.name, stage.key, "start", f"attempt {attempt}")
            started = time.time()
            (folder / "metrics.json").unlink(missing_ok=True)
            reason = _run_process(project, stage, folder, allow_download, echo)
            seconds = time.time() - started
            if not reason or (project.out / "STOP").exists():
                break
            state.put(stage.name, stage.key, "failed", attempt, seconds, error=reason)
            state.event(stage.name, stage.key, "failed", reason)

        metrics_path = folder / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        outputs = measure_outputs(folder, stage.kind.outputs)
        missing = [name for name in stage.kind.outputs if name not in outputs]
        if not reason and missing:
            reason = f"did not write {', '.join(missing)}"
        gates = [] if reason else failed_gates(stage, metrics)
        if gates:
            reason = "gate failed: " + "; ".join(gates)
        status = "done" if not reason else "failed"
        state.put(stage.name, stage.key, status, attempt, seconds, metrics, outputs, reason)
        state.event(stage.name, stage.key, status, reason or json.dumps(metrics))
        if reason:
            raise HarnessError(
                "stage-failed", f"{stage.name}: {reason}\n{_tail(folder / 'log.txt')}",
                "change the settings or the data, then plan again" if gates else
                f"read {folder / 'log.txt'}, then apply again, it resumes where it stopped")
        echo(f"[harness] {stage.name}: done in {seconds / 60:.1f} min {json.dumps(metrics)}")
    return {"project": project.name, "status": "done"}
