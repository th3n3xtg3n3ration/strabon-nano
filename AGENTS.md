# Working on Strabon

Rules for anyone, person or agent, who changes this repository.

## Stance

Humans steer, agents execute. When a run goes wrong, fix the harness, not the
one result: add the missing check, gate or test, so the next run cannot fail
the same way.

## Rules

1. Run `make -j4 check` before you finish: the linter, the docs check and
   every suite. The tests need no network and no downloaded model: they use a
   tiny random model and a scripted teacher.
2. Deterministic before generative. If a check can be code (a test, a filter,
   a gate), it is code, not a prompt.
3. Nothing trains on a prompt whose split is `test`. A test enforces it.
4. Every stage runs through the harness: `plan`, then `apply --approve <id>`.
   Do not start a training module by hand, its result would have no record.
5. Every stage can be cut at any moment and resumed. It appends to its files,
   skips what is there and respects `ctx.out_of_time()`.
6. Models are downloaded only with `--allow-download`, which the owner gives.
7. A later stage is not assumed to be better. `evaluate` promotes a model only
   when held-out prompts say so.
8. Train only on answers whose licence allows it. Teachers are open models
   under Apache 2.0. Do not use a commercial API as a teacher.
9. Every error says how to fix it, and every harness command takes `--json`.
10. When a code change makes old results of a stage wrong, raise the `version`
    of its kind, so the harness runs it again.

## Where things go

| Change | Place |
|---|---|
| A setting of a run | `configs/<name>.json` |
| A rule the model should follow | `configs/constitution.json` |
| A new kind of stage | `strabon/align/`, with `@kind`, and a test in `tests/test_align.py` |
| Planning, state, limits, gates | `strabon/harness/`, and `tests/test_harness.py` |
| An objective | `strabon/align/losses.py`, checked against a hand calculation |
| A diagram | `scripts/draw_diagrams.py`, then `make diagrams` |
| A guide | `docs/`, in Turkish, with real output, linked from `docs/README.md` |
