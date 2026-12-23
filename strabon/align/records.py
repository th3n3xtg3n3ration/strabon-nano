"""
JSON Lines records, written so that a crash loses at most the last line.

prompts.jsonl  {id, kind: chat|code, split, category, messages, tests?, entry?}
sft.jsonl      {id, messages}                      the last message is the answer
pairs.jsonl    {id, messages, chosen, rejected, source}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path


def record_id(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def read(*paths: str | Path) -> list[dict]:
    """Read records. A torn last line, left by a crash, is skipped."""
    records = []
    for path in paths:
        lines = Path(path).read_text(encoding="utf-8").split("\n")
        for number, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if number != len(lines) - 1:
                    raise ValueError(f"{path}:{number + 1} is not valid JSON") from None
    return records


class Writer:
    """Append records and remember the ids already there, so a stage can resume."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.records = read(self.path) if self.path.exists() else []
        if self.records or self.path.exists():      # drop a torn last line
            write(self.path, self.records)
        self.ids = {record["id"] for record in self.records}
        self.handle = self.path.open("a", encoding="utf-8")

    def add(self, record: dict) -> None:
        self.handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.handle.flush()
        self.records.append(record)
        self.ids.add(record["id"])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()


def write(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                         encoding="utf-8")
    temporary.replace(path)


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def is_near_duplicate(text: str, seen: list[set[str]], threshold: float = 0.7) -> bool:
    current = words(text)
    return any(len(current & other) / max(1, len(current | other)) >= threshold
               for other in seen)


def assign_splits(records: list[dict], held_out: float = 0.1) -> None:
    """Mark a fixed share of each kind as test. Ranked by id, so it never depends on order."""
    for kind in {r["kind"] for r in records}:
        group = sorted((r for r in records if r["kind"] == kind), key=lambda r: r["id"])
        size = max(1, round(len(group) * held_out)) if len(group) > 1 else 0
        for index, record in enumerate(group):
            record["split"] = "test" if index < size else "train"
