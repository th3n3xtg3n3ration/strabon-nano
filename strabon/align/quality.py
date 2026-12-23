"""Rules that text must pass before a model learns from it. Code, not prompts."""

from __future__ import annotations

import re

from strabon.data import turkish_ratio, turkish_specific_ratio

_FENCE = re.compile(r"```[ \t]*(\w*)[^\n]*\n(.*?)```", re.S)
_LEAK = re.compile(r"</?think>|<\|im_(start|end)\|>|<\|endoftext\|>"
                   r"|^\s*(okay|alright|hmm|let me|wait),?\s", re.I)


# Vietnamese, Cyrillic, Arabic, Japanese, Chinese and Korean letters. Small
# multilingual models slip these into the middle of Turkish words.
_FOREIGN = re.compile("[\u1ea0-\u1eff\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff"
                      "\u4e00-\u9fff\uac00-\ud7af]")


def code_blocks(text: str) -> list[str]:
    return [body.strip() for _, body in _FENCE.findall(text)]


def python_code(text: str) -> str:
    """The longest Python block, or the whole text when it has no code fence."""
    blocks = [b for lang, b in _FENCE.findall(text)
              if lang.lower() in ("", "python", "py", "python3")]
    return max(blocks, key=len).strip() if blocks else text.strip()


def prose(text: str) -> str:
    text = _FENCE.sub(" ", text)
    return re.sub(r"`[^`]*`", " ", text)


def is_turkish(text: str) -> bool:
    """Judge the prose only. Short prose passes, it has too few letters to measure."""
    body = prose(text)
    if sum(c.isalpha() for c in body) < 40:
        return turkish_ratio(body) > 0.8 or not body.strip()
    return turkish_ratio(body) > 0.9 and turkish_specific_ratio(body) > 0.03


def repeats(text: str, size: int = 8, limit: int = 3) -> bool:
    """True when some run of `size` words appears more than `limit` times."""
    tokens, counts = text.split(), {}
    for i in range(len(tokens) - size + 1):
        gram = tuple(tokens[i:i + size])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] > limit:
            return True
    return False


def problem(text: str, kind: str = "chat") -> str:
    """Why an answer is unusable, or an empty string. Only code may come without prose."""
    text = text.strip()
    if len(text) < 2:
        return "empty"
    if _LEAK.search(text):
        return "leaked reasoning or control tokens"
    if text.count("```") % 2:
        return "unfinished code block"
    if kind == "chat" and not any(c.isalpha() for c in prose(text)):
        return "only code, nothing said"
    if _FOREIGN.search(prose(text)):
        return "foreign letters"
    if repeats(text):
        return "repeats itself"
    if not is_turkish(text):
        return "not Turkish"
    return ""
