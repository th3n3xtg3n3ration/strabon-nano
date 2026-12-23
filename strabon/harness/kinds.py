"""
Registry of stage kinds.

A kind is a brick with one job. It declares its parameters, so a project file
is checked before anything runs, and `harness kinds` can describe it.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

REQUIRED = object()

# Parameter types. "model" is a stage reference, a local folder or a Hugging
# Face id. "data" is a list of files. "path" is a file whose content counts.
TYPES = ("int", "float", "str", "bool", "model", "models", "data", "path", "teacher")


@dataclass
class Param:
    type: str
    default: Any = REQUIRED
    help: str = ""


@dataclass
class Kind:
    name: str
    help: str
    run: Callable
    params: dict[str, Param]
    outputs: list[str]
    version: int = 1        # raise it when a code change makes old results wrong
    metrics: list[str] = field(default_factory=list)


REGISTRY: dict[str, Kind] = {}


def kind(name: str, help: str, params: dict[str, Param], outputs: list[str],
         metrics: list[str], version: int = 1):
    def register(function: Callable) -> Callable:
        REGISTRY[name] = Kind(name, help, function, params, outputs, version, metrics)
        return function
    return register


def load_builtin() -> dict[str, Kind]:
    """Import the modules that register the built-in kinds."""
    for module in ("generate", "train", "evaluate"):
        importlib.import_module(f"strabon.align.{module}")
    return REGISTRY
