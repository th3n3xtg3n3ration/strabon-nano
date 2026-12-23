# Changelog

All notable changes to Strabon Nano are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Added

- **Harness** — plan, approve, apply, resume, gates, time limits and a SQLite
  record for multi-stage runs (`strabon/harness/`)
- **Post-training** — distillation from an open teacher, GKD, Constitutional
  AI, RLAIF, a reward model, DPO, GRPO with test-based code rewards, and
  evaluation that promotes a model only on held-out results (`strabon/align/`)
- **Chat** — a terminal chat that runs code on request and records human
  preferences for the next training round (`strabon/align/chat.py`)
- **Run configurations** — `smoke`, `mac`, `gpu-l4` and `gpu-a100`, with a
  setup script for a Google GPU (`configs/`, `scripts/setup_gpu.sh`)
- `make check`, a pre-push hook, a CI workflow and `AGENTS.md`
- Pretraining and sampling on Apple GPUs, and tests of the training loop
- Chapter 7 rewritten as a guide with a first run step by step, and chapter 8
  on the harness
- Four diagrams drawn from one palette by `scripts/draw_diagrams.py`, and a
  test that keeps links, drawings and the palette consistent
- `ruff` as a linter in `make check`, with `requirements-dev.txt`

### Fixed

- The data loader refused a file of exactly one window and never used the last
  token as a target
- `--resume` forgot the best validation loss, so a worse model could replace
  `best.pt`, and it started the data order over. A resumed run now ends with
  the same weights as an uninterrupted one
- The speed benchmark left its traces in the optimiser state
- The finished model was never considered for `best.pt`, and a run shorter than
  `eval_every` left no `best.pt` at all
- Validation used different batches each time, so losses were not comparable
- The logged loss was that of the last micro-batch, not the mean
- Checkpoints are written whole or not at all, and are loaded without running
  pickled code
- bf16 is chosen only where the GPU has hardware for it
- The GPU check from main refused L4 and RTX 4090 cards (sm_89), which run the
  sm_86 kernels every wheel carries
- Post-training training steps no longer compute logits for the prompt, which
  with gradient checkpointing on Apple GPUs halved the memory of a DPO step
- The harness could miss stage kinds when a module had been imported first,
  and it waited forever on a process the kernel had not released
- Judge verdicts survive a cut evaluation, long chats are trimmed to fit the
  context, and a stage does not start with less than 5 GB of free disk

---

## [0.1.0] — 2026-08-19

### Added

- **Tokenizer** — Turkish byte-level BPE with apostrophe-aware pre-tokenization
  and `%TR` vocabulary alignment metric (`strabon/tokenizer.py`)
- **Data pipeline** — download, filter, deduplicate and tokenize FineWeb-2
  (`tur_Latn`) and Turkish Wikipedia into flat `.bin` files (`strabon/data.py`)
- **Model** — decoder-only transformer with RMSNorm, RoPE, grouped-query
  attention, SwiGLU, tied embeddings, no biases (`strabon/model.py`)
- **Training loop** — AMP (bf16/fp16/fp32 auto-select), cosine schedule with
  linear warmup, gradient clipping, accumulation, wall-clock budget via
  `--minutes` (`strabon/train.py`)
- **Sampling** — temperature, top-k and top-p decoding from a checkpoint
  (`strabon/sample.py`)
- **Configuration** — five presets (`debug`, `nano-10m`, `nano-25m`,
  `nano-50m`, `mini-500m`) with closed-form parameter accounting
  (`strabon/config.py`)
- **Tests** — 33 offline tests covering initial loss, causality, gradient
  flow, RoPE norm preservation, BPE correctness and data filters
  (`tests/`)
- **Kaggle runner** — one-command script for a timed GPU run
  (`scripts/run_kaggle.py`)
- **Technical documentation** — six-part Turkish-language reference covering
  theory and implementation (`docs/`)
