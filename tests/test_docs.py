"""
Checks of the documentation: links, drawings and the palette.

Run with:  python -m tests.test_docs
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import draw_diagrams  # noqa: E402  (a script, not a package)

RESULTS: list[tuple[str, bool, str]] = []
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)|(?:src|srcset)=\"([^\"]+)\"")


def check(name: str, passed: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(passed), "" if passed else detail))


def documents() -> list[Path]:
    return sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"),
                   *(ROOT / ".github").rglob("*.md")])


def main() -> int:
    broken = []
    for document in documents():
        text = re.sub(r"```.*?```", "", document.read_text(encoding="utf-8"), flags=re.S)
        for match in LINK.finditer(text):
            target = (match.group(1) or match.group(2)).split("#")[0]
            if not target or re.match(r"[a-z]+:", target):
                continue        # a web address or an anchor on the same page
            if not (document.parent / target).exists():
                broken.append(f"{document.relative_to(ROOT)} -> {target}")
    check("every link and picture in the documents exists", not broken, ", ".join(broken))

    chapters = sorted((ROOT / "docs").glob("0*.md"))
    lost = [c.name for c in chapters if "(README.md)" not in c.read_text(encoding="utf-8")]
    check("every chapter links back to the contents", not lost, ", ".join(lost))
    index = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    missing = [c.name for c in chapters if f"({c.name})" not in index]
    check("the contents list every chapter", not missing, ", ".join(missing))

    drawn = draw_diagrams.render()
    stale = [name for name, text in drawn.items()
             if (draw_diagrams.OUT / name).read_text(encoding="utf-8") != text]
    check("the drawings are the output of scripts/draw_diagrams.py", not stale,
          "run `make diagrams`: " + ", ".join(stale))
    invalid = []
    for name, text in drawn.items():
        try:
            ElementTree.fromstring(text)
        except ElementTree.ParseError as error:
            invalid.append(f"{name}: {error}")
    check("every drawing is valid SVG", not invalid, ", ".join(invalid))
    allowed = {colour.upper() for colour in draw_diagrams.PALETTE.values()}
    outside = sorted({colour.upper() for text in drawn.values()
                      for colour in re.findall(r"#[0-9A-Fa-f]{6}\b", text)} - allowed)
    check("the drawings use only the palette", not outside, ", ".join(outside))
    pictured = {name for document in documents()
                for name in re.findall(r"assets/([\w-]+\.svg)", document.read_text("utf-8"))}
    unused = sorted(set(drawn) - pictured)
    check("every drawing appears in a document", not unused, ", ".join(unused))

    suites = {p.stem for p in (ROOT / "tests").glob("test_*.py")}
    listed = set(re.search(r"TESTS := (.*?)\n\n", (ROOT / "Makefile").read_text(),
                           re.S).group(1).replace("\\", " ").split())
    check("make check runs every test suite", suites == listed,
          f"missing {sorted(suites - listed)}, unknown {sorted(listed - suites)}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    check("the README names every test suite", all(f"`{s}`" in readme for s in suites),
          ", ".join(s for s in sorted(suites) if f"`{s}`" not in readme))

    for name, passed, detail in RESULTS:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    failed = sum(not passed for _, passed, _ in RESULTS)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} documentation tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
