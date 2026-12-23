"""
Project files: parse, check, order the stages and give each one a key.

A stage uses another stage's result by writing "@stage/file" as a value. That
reference is the only way to declare a dependency, so the graph can never
disagree with the parameters.

The key of a stage is a hash of its kind, its parameters, the content of the
files it reads and the keys of the stages it depends on. Results live in a
folder named by the key. The same project therefore always gives the same
plan, a changed setting never overwrites an older result, and a run that was
cut short finds its own folder again.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import HarnessError
from .kinds import REQUIRED, Kind, load_builtin

OPERATORS = {
    ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b, "<": lambda a, b: a < b, "==": lambda a, b: a == b,
}
_STAGE_FIELDS = {"kind", "with", "minutes", "attempts", "gates"}
_PROJECT_FIELDS = {"name", "about", "out", "defaults", "stages"}


@dataclass
class Stage:
    name: str
    kind: Kind
    params: dict[str, Any]
    needs: list[str]
    minutes: float
    attempts: int
    gates: list[list]
    key: str = ""


@dataclass
class Project:
    name: str
    path: Path
    out: Path
    stages: dict[str, Stage] = field(default_factory=dict)   # in run order

    def folder(self, stage: str) -> Path:
        return self.out / stage / self.stages[stage].key

    def resolve(self, value: Any) -> Any:
        """Turn "@stage/file" references into paths, at any depth."""
        if isinstance(value, str) and value.startswith("@"):
            stage, _, rest = value[1:].partition("/")
            return str(self.folder(stage) / rest) if rest else str(self.folder(stage))
        if isinstance(value, list):
            return [self.resolve(item) for item in value]
        if isinstance(value, dict):
            return {name: self.resolve(item) for name, item in value.items()}
        return value


def _references(value: Any) -> set[str]:
    if isinstance(value, str) and value.startswith("@"):
        return {value[1:].partition("/")[0]}
    if isinstance(value, list):
        return set().union(*(_references(item) for item in value)) if value else set()
    if isinstance(value, dict):
        return _references(list(value.values()))
    return set()


def _type_ok(expected: str, value: Any) -> bool:
    if value is None:
        return True
    if expected == "bool":
        return isinstance(value, bool)
    if expected == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "data":
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    if expected in ("models", "teacher"):
        return isinstance(value, dict)
    return isinstance(value, str)


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "absent"


def load(path: str | Path) -> Project:
    """Read and check a project file. Every problem is reported at once."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HarnessError("no-project", f"{path} does not exist",
                           "pass a file from configs/, such as configs/smoke.json") from None
    except json.JSONDecodeError as error:
        raise HarnessError("bad-json", f"{path}:{error.lineno}:{error.colno}: {error.msg}",
                           "correct the JSON at that position") from None

    kinds = load_builtin()
    problems: list[str] = [f"unknown project field '{name}'"
                           for name in raw if name not in _PROJECT_FIELDS]
    defaults = raw.get("defaults", {})
    stages: dict[str, Stage] = {}

    for name, body in raw.get("stages", {}).items():
        for extra in set(body) - _STAGE_FIELDS:
            problems.append(f"stage {name}: unknown field '{extra}'")
        kind = kinds.get(body.get("kind", ""))
        if kind is None:
            problems.append(f"stage {name}: unknown kind '{body.get('kind')}', "
                            f"use one of {', '.join(sorted(kinds))}")
            continue
        given = body.get("with", {})
        for extra in set(given) - set(kind.params):
            problems.append(f"stage {name}: {kind.name} has no parameter '{extra}', "
                            f"it has {', '.join(kind.params)}")
        params = {}
        for key, spec in kind.params.items():
            value = given.get(key, defaults.get(key, spec.default))
            if value is REQUIRED:
                problems.append(f"stage {name}: parameter '{key}' is missing")
            elif not _type_ok(spec.type, value):
                problems.append(f"stage {name}: '{key}' must be of type {spec.type}")
            else:
                params[key] = value
        gates = body.get("gates", [])
        for gate in gates:
            if len(gate) != 3 or gate[1] not in OPERATORS or gate[0] not in kind.metrics:
                problems.append(f"stage {name}: gate {gate} must be [metric, operator, number] "
                                f"with a metric of {kind.metrics}")
        stages[name] = Stage(name, kind, params, sorted(_references(params)),
                             float(body.get("minutes", 60)), int(body.get("attempts", 2)), gates)

    for stage in stages.values():
        for need in stage.needs:
            if need not in stages:
                problems.append(f"stage {stage.name}: refers to unknown stage '@{need}'")
    if not stages:
        problems.append("the project has no stages")
    if problems:
        raise HarnessError("bad-project", f"{path} has {len(problems)} problem(s):\n    "
                           + "\n    ".join(sorted(problems)),
                           "correct the lines above, `harness kinds` lists every parameter")

    ordered: dict[str, Stage] = {}
    while len(ordered) < len(stages):
        ready = [s for s in stages.values()
                 if s.name not in ordered and all(n in ordered for n in s.needs)]
        if not ready:
            raise HarnessError("cycle", "the stages refer to each other in a circle",
                               "remove one of the '@' references that closes the circle")
        for stage in ready:
            ordered[stage.name] = stage

    for stage in ordered.values():
        files = {}
        for key, spec in stage.kind.params.items():
            value = stage.params.get(key)
            paths = [value] if spec.type == "path" else value if spec.type == "data" else []
            for item in paths or []:
                if item and not item.startswith("@"):
                    files[item] = _file_digest(Path(item))
        payload = json.dumps([stage.kind.name, stage.kind.version, stage.params, files,
                              {n: ordered[n].key for n in stage.needs}],
                             sort_keys=True, ensure_ascii=False)
        stage.key = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    name = raw.get("name", path.stem)
    return Project(name, path, Path(raw.get("out", f"out/{name}")), ordered)
