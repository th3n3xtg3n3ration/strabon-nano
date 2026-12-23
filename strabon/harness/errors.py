"""Errors that say what went wrong and how to fix it, for people and agents alike."""

from __future__ import annotations


class HarnessError(Exception):
    """A problem with a code, a message and a fix."""

    def __init__(self, code: str, message: str, fix: str):
        super().__init__(message)
        self.code, self.message, self.fix = code, message, fix

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "fix": self.fix}

    def __str__(self) -> str:
        return f"{self.code}: {self.message}\n  fix: {self.fix}"
