"""Work out what has to run, without running anything."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .project import Project, Stage
from .state import State


def cached_model(name: str) -> bool:
    """True when a Hugging Face model's weights are already on this machine."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    snapshots = hub / ("models--" + name.replace("/", "--")) / "snapshots"
    return any(file.exists() for file in snapshots.glob("*/*.safetensors"))


def measure_outputs(folder: Path, names: list[str]) -> dict[str, int]:
    """Size of each declared output, folders counted whole. Missing ones are left out."""
    sizes = {}
    for name in names:
        path = folder / name
        if path.is_dir():
            sizes[name] = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        elif path.is_file():
            sizes[name] = path.stat().st_size
    return sizes


def _downloads(stage: Stage) -> list[str]:
    names = []
    for key, spec in stage.kind.params.items():
        value = stage.params.get(key)
        candidates = ([value] if spec.type == "model" else
                      list(value.values()) if spec.type == "models" else
                      [value["model"]] if spec.type == "teacher" and value["kind"] == "vllm"
                      else [])
        names += [c for c in candidates if c and not c.startswith("@")
                  and not Path(c).exists() and not cached_model(c)]
    return names


def make_plan(project: Project, state: State) -> dict:
    steps, rerun = [], set()
    for stage in project.stages.values():
        record = state.get(stage.name, stage.key)
        folder = project.folder(stage.name)
        broken = [n for n in stage.needs if n in rerun]
        if record and record["status"] == "done" and not broken:
            intact = measure_outputs(folder, stage.kind.outputs) == record["outputs"]
            action, why = (("keep", "finished") if intact
                           else ("run", "its results were changed or removed"))
        elif broken:
            action, why = "run", f"waits for {', '.join(broken)}"
        elif folder.exists():
            action, why = "resume", (record["error"] if record and record["error"]
                                     else "was cut short")
        else:
            action, why = "run", "never ran with these settings"
        if action != "keep":
            rerun.add(stage.name)
        steps.append({"stage": stage.name, "kind": stage.kind.name, "key": stage.key,
                      "action": action, "why": why.splitlines()[0][:100],
                      "max_minutes": stage.minutes,
                      "downloads": _downloads(stage) if action != "keep" else []})
    downloads = sorted({name for step in steps for name in step["downloads"]})
    body = "".join(f"{s['stage']}{s['key']}{s['action']}" for s in steps) + ",".join(downloads)
    return {"project": project.name, "id": hashlib.sha256(body.encode()).hexdigest()[:8],
            "steps": steps, "downloads": downloads,
            "to_run": sum(s["action"] != "keep" for s in steps),
            "max_minutes": sum(s["max_minutes"] for s in steps if s["action"] != "keep")}
