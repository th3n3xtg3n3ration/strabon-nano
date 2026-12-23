"""Run state in SQLite: what finished, what it measured, and every event."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
  stage TEXT, key TEXT, status TEXT, attempts INTEGER, seconds REAL,
  metrics TEXT, outputs TEXT, error TEXT, updated REAL, PRIMARY KEY (stage, key));
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY, at REAL, stage TEXT, key TEXT, event TEXT, detail TEXT);
"""


class State:
    def __init__(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(out / "harness.db")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)

    def get(self, stage: str, key: str) -> dict | None:
        row = self.db.execute("SELECT * FROM results WHERE stage=? AND key=?",
                              (stage, key)).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["metrics"] = json.loads(record["metrics"] or "{}")
        record["outputs"] = json.loads(record["outputs"] or "{}")
        return record

    def put(self, stage: str, key: str, status: str, attempts: int = 0, seconds: float = 0.0,
            metrics: dict | None = None, outputs: dict | None = None, error: str = "") -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?)",
                            (stage, key, status, attempts, seconds, json.dumps(metrics or {}),
                             json.dumps(outputs or {}), error, time.time()))

    def event(self, stage: str, key: str, event: str, detail: str = "") -> None:
        with self.db:
            self.db.execute("INSERT INTO events (at, stage, key, event, detail) VALUES (?,?,?,?,?)",
                            (time.time(), stage, key, event, detail))

    def events(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows][::-1]
