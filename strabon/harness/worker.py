"""Runs one stage inside its own process. Started by the runner only."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from .project import load


class Context:
    """What a stage sees: its parameters, its folder and how long it has left."""

    def __init__(self, params: dict, folder: Path):
        self.p = SimpleNamespace(**params)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.deadline = float(os.environ.get("HARNESS_DEADLINE", "inf"))

    def out_of_time(self) -> bool:
        return time.time() > self.deadline


def main() -> None:
    # SIGTERM becomes an exception, so files and temporary folders are closed properly.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    project = load(sys.argv[1])
    stage = project.stages[sys.argv[2]]
    if stage.key != sys.argv[3]:
        sys.exit("the project, a file it reads or the code changed after the plan was approved; "
                 "make a new plan")
    context = Context(project.resolve(stage.params), project.folder(stage.name))
    metrics = stage.kind.run(context)
    temporary = context.folder / "metrics.json.tmp"
    temporary.write_text(json.dumps(metrics, indent=2))
    temporary.replace(context.folder / "metrics.json")


if __name__ == "__main__":
    main()
