"""
The harness command line.

    python -m strabon.harness check  configs/smoke.json
    python -m strabon.harness plan   configs/smoke.json
    python -m strabon.harness apply  configs/smoke.json --approve <plan id>
    python -m strabon.harness status configs/smoke.json
    python -m strabon.harness log    configs/smoke.json
    python -m strabon.harness stop   configs/smoke.json
    python -m strabon.harness stale  configs/smoke.json
    python -m strabon.harness kinds
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time

from .errors import HarnessError
from .kinds import REQUIRED, load_builtin
from .plan import make_plan
from .project import load
from .runner import apply, is_active
from .state import State


def _kinds() -> dict:
    return {name: {"help": k.help, "outputs": k.outputs, "metrics": k.metrics,
                   "params": {p: {"type": s.type, "help": s.help,
                                  **({"required": True} if s.default is REQUIRED
                                     else {"default": s.default})}
                              for p, s in k.params.items()}}
            for name, k in sorted(load_builtin().items())}


def _status(project, state) -> dict:
    stages = []
    for stage in project.stages.values():
        record = state.get(stage.name, stage.key) or {}
        status = record.get("status", "waiting")
        if status == "running" and not is_active(project):
            status = "cut"          # the machine or the process went away
        stages.append({"stage": stage.name, "status": status,
                       "minutes": round(record.get("seconds", 0) / 60, 1),
                       "metrics": record.get("metrics", {}), "error": record.get("error", ""),
                       "folder": str(project.folder(stage.name))})
    return {"project": project.name, "stages": stages}


def _stale(project) -> dict:
    """Result folders that the current settings do not use. Listed, never deleted."""
    used = {project.folder(name) for name in project.stages}
    found = [p for name in project.stages for p in (project.out / name).glob("*")
             if p.is_dir() and p not in used]
    return {"folders": [{"path": str(p), "megabytes": round(
        sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 1)} for p in found]}


def _show(command: str, result: dict) -> None:
    if command == "plan":
        for s in result["steps"]:
            print(f"  {s['action']:7} {s['stage']:14} {s['key']}  {s['why']}")
        if result["downloads"]:
            print("  downloads: " + ", ".join(result["downloads"]))
        print(f"plan {result['id']}: {result['to_run']} to run, "
              f"at most {result['max_minutes']:g} minutes")
    elif command == "status":
        for s in result["stages"]:
            detail = s["error"] or json.dumps(s["metrics"], ensure_ascii=False)
            print(f"  {s['status']:8} {s['stage']:14} {s['minutes']:>6} min  {detail}")
    elif command == "log":
        for e in result["events"]:
            at = time.strftime("%m-%d %H:%M:%S", time.localtime(e["at"]))
            print(f"  {at} {e['stage']:14} {e['event']:7} {e['detail']}")
    elif command == "kinds":
        for name, k in result.items():
            print(f"{name}: {k['help']}")
            for p, s in k["params"].items():
                default = "required" if s.get("required") else f"default {s['default']}"
                print(f"    {p} ({s['type']}, {default}) {s['help']}")
    elif command == "check":
        print(f"ok: {result['project']}, {len(result['stages'])} stages")
    elif command == "stop":
        print(f"{result['project']}: the running stage is asked to stop")
    elif command == "stale":
        for f in result["folders"]:
            print(f"  {f['megabytes']:>8} MB  {f['path']}")
        print(f"{len(result['folders'])} unused folders, nothing deleted")
    else:
        print(f"{result['project']}: {result['status']}")


def run(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="harness", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "plan", "apply", "status", "log",
                                            "stop", "stale", "kinds"])
    parser.add_argument("project", nargs="?", default="configs/smoke.json")
    parser.add_argument("--approve", default="", help="the id printed by `plan`")
    parser.add_argument("--allow-download", action="store_true",
                        help="let stages fetch missing models from Hugging Face")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "kinds":
            result = _kinds()
        else:
            project = load(args.project)
            if args.command == "check":
                result = {"project": project.name, "ok": True, "stages": list(project.stages)}
            elif args.command == "stop":
                project.out.mkdir(parents=True, exist_ok=True)
                (project.out / "STOP").touch()
                result = {"project": project.name, "stopping": True}
            elif args.command == "stale":
                result = _stale(project)
            elif args.command == "apply":
                echo = (lambda line: print(line, file=sys.stderr, flush=True)) if args.json \
                    else (lambda line: print(line, flush=True))
                # A closed terminal or a kill must end the running stage too.
                for name in ("SIGTERM", "SIGHUP"):
                    signal.signal(getattr(signal, name), lambda *_: sys.exit(143))
                result = apply(project, args.approve, args.allow_download, echo)
            else:
                state = State(project.out)
                result = {"plan": lambda: make_plan(project, state),
                          "status": lambda: _status(project, state),
                          "log": lambda: {"events": state.events()}}[args.command]()
    except HarnessError as error:
        print(json.dumps({"error": error.to_dict()}, ensure_ascii=False) if args.json
              else str(error), file=sys.stdout if args.json else sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        _show(args.command, result)
    return 0
