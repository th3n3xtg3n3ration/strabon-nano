# Contributing to Strabon Nano

Thank you for your interest in contributing! This document covers everything
you need to know before opening a pull request.

---

## Getting started

```bash
git clone https://github.com/th3n3xtg3n3ration/strabon-nano.git
cd strabon-nano
pip install -r requirements.txt
```

---

## Running the tests

All tests run **offline** — no dataset, no network and no downloaded model.

```bash
pip install -r requirements-dev.txt
make -j4 check      # the linter, the docs check and every test suite
make hooks          # run it before each push
```

A single suite runs on its own, for example `python -m tests.test_model`. The
README lists every suite and what it checks.

All tests must pass before you push. If your change is expected to affect a
test value (e.g. you changed an architecture constant), update the test and
explain why in the PR description.

---

## What to work on

- **Bug fixes** — always welcome. Open an issue first if the fix is non-trivial.
- **Documentation improvements** — typos, clarifications, additional derivations.
- **New presets** — add them to `strabon/config.py` and document the expected
  parameter count.
- **Performance improvements** — include a before/after throughput measurement
  (`tok/s` from the training log).
- **New features** — open an issue first to discuss scope and design.

---

## Code style

- `make lint` runs `ruff` with the rules in `ruff.toml`. Lines stay under
  100 characters.
- Follow the style already present in each file.
- No type-annotation changes are required, but new public functions should
  carry type hints matching the rest of the codebase.
- Keep imports at the top of the file; use `from __future__ import annotations`
  in every module (already present).
- No new dependencies without discussion. The core dependency list is small by
  design: `torch`, `tokenizers`, `datasets`, `numpy`.

## Documentation

- The chapters in `docs/` are Turkish. Short sentences, one idea each; a
  command comes with the output it really prints.
- Diagrams come from `scripts/draw_diagrams.py` and its palette. Change the
  script and run `make diagrams`; never edit the SVG files by hand.

---

## Commit messages

Use the imperative mood and keep the subject line under 72 characters:

```
fix: use inspect.signature to detect fused AdamW support
docs: add navigation banners to all docs/ files
feat: add nano-100m preset
test: verify GQA output shape for n_kv_head < n_head
```

Prefix: `fix:`, `feat:`, `docs:`, `test:`, `refactor:`, `chore:`.

---

## Pull request checklist

- [ ] `make -j4 check` passes locally
- [ ] New behaviour is covered by a test (if applicable)
- [ ] Documentation is updated (if the change affects user-visible behaviour)
- [ ] The PR description explains *what* and *why*, not just *how*

---

## Reporting issues

Use the issue templates:

- **Bug report** — unexpected error, wrong output, broken test
- **Feature request** — new capability or preset

Please include the PyTorch version, CUDA version (if relevant), and the exact
command you ran.
