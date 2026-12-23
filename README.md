<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
    <img alt="Strabon Nano Logo" src="docs/assets/logo.svg" width="600">
  </picture>
</p>

# Strabon Nano

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: ODC-By](https://img.shields.io/badge/data-ODC--By-green.svg)](https://opendatacommons.org/licenses/by/)
[![Data: CC BY-SA 4.0](https://img.shields.io/badge/data-CC%20BY--SA%204.0-green.svg)](https://creativecommons.org/licenses/by-sa/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

A Turkish language model, built in the open and measured at every step.

The project has two parts:

1. **Pretraining.** A small model trained from scratch: data, tokenizer, model,
   training loop and sampling, all in this repository, with no pretrained
   weights. The goal is a complete, measured, reproducible pipeline, not a
   usable assistant.
2. **Post-training.** An open base model (Qwen, Apache 2.0) turned into an
   assistant that chats in Turkish and writes code: distillation, Constitutional
   AI, RLAIF, a reward model, DPO and GRPO, run and recorded by a harness.

The documentation is in Turkish and starts at [docs/README.md](docs/README.md).

---

## Pretraining in one hour

![Pretraining pipeline](docs/assets/pretraining.svg)

Kaggle gives 30 free GPU hours a week. In a new notebook, set **Accelerator:
GPU T4 x2** and **Internet: On**, then run:

```python
!rm -rf strabon-nano
!git clone https://github.com/th3n3xtg3n3ration/strabon-nano.git
%cd strabon-nano
!pip install -q -r requirements.txt
!python scripts/run_kaggle.py --stage all --minutes 60
```

This downloads the corpus, trains a tokenizer, encodes the data, trains for
exactly sixty minutes and prints three samples.

The same steps by hand:

```bash
pip install -r requirements.txt
python -m strabon.data download --fineweb-docs 250000 --wiki-docs 60000
python -m strabon.tokenizer --vocab-size 16384
python -m strabon.data tokenize
python -m strabon.train --config nano-10m --minutes 60
python -m strabon.sample --prompt "Türkiye'nin en büyük şehri"
```

`--minutes 60` measures the speed of the machine first and fits the learning
rate schedule to the time, so the run ends on time with the schedule fully
decayed. `--resume out/strabon-nano/last.pt` continues a cut run and reaches the same
weights as an uncut one.

---

## Post-training

![Post-training pipeline](docs/assets/post-training.svg)

Every run is a JSON file in `configs/`. The harness shows a plan, runs only the
plan you approved, records every stage and resumes after a cut:

```bash
pip install -r requirements-align.txt
python -m strabon.harness plan configs/smoke.json
python -m strabon.harness apply configs/smoke.json --approve <plan id>
python -m strabon.align.chat --project configs/smoke.json
```

| Config | Hardware | Student | Teacher |
|---|---|---|---|
| `smoke` | 16 GB Mac | hamza-small, only proves the pipeline | Qwen3 8B (Ollama) |
| `mac` | 16 GB Mac | Qwen3 0.6B | Qwen3 8B (Ollama) |
| `gpu-l4` | 24 GB GPU | Qwen3.5 2B | Qwen3.5 9B (vLLM) |
| `gpu-a100` | 40 GB GPU | Qwen3.5 4B | Qwen3.5 9B (vLLM) |

Held-out prompts never reach training, code is scored by tests rather than by
a judge, and a later stage becomes the champion only when it measurably beats
the earlier ones. See [chapter 7](docs/07-post-training.md) and
[chapter 8](docs/08-harness.md).

---

## Repository

| Path | Purpose |
|---|---|
| `strabon/config.py` | Model presets and parameter accounting |
| `strabon/data.py` | Download, filter and encode the corpus into `.bin` files |
| `strabon/tokenizer.py` | Turkish byte-level BPE and the `%TR` metric |
| `strabon/model.py` | RMSNorm, RoPE, grouped-query attention, SwiGLU, tied weights |
| `strabon/train.py` | Training loop with mixed precision and a wall-clock budget |
| `strabon/sample.py` | Text generation from a checkpoint |
| `strabon/align/` | Post-training stages, evaluation and chat |
| `strabon/harness/` | Plans, runs, resumes and records the stages |
| `configs/` | Post-training runs, the constitution and topic seeds |
| `scripts/` | Kaggle runner, GPU setup, the diagrams of the docs |
| `tests/` | Offline tests: no dataset, no network, no downloaded model |

---

## Documentation

| Chapter | Scope |
|---|---|
| [1. Problem tanımı](docs/01-problem-statement-and-objective.md) | Autoregressive factorisation, cross-entropy, the `log V` check, causality |
| [2. Model mimarisi](docs/02-model-architecture.md) | RMSNorm, attention and `sqrt(d_h)`, GQA, RoPE, SwiGLU, weight tying, parameter and FLOP formulas |
| [3. Eğitim yordamı](docs/03-training-procedure.md) | AdamW, warmup and cosine schedule, clipping, mixed precision, the time budget, checkpoints |
| [4. Tokenizasyon](docs/04-tokenization.md) | BPE, pre-tokenization, fertility and %TR, Turkish morphology, data filters |
| [5. Ölçekleme ve doğrulama](docs/05-scaling-analysis-and-validation.md) | Chinchilla, the Turkish data ceiling, sampling, why each test exists |
| [Ek A. Notasyon](docs/06-notation-and-terms.md) | Symbols, glossary, concept-to-code map |
| [7. Eğitim sonrası hizalama](docs/07-post-training.md) | A first run step by step, every method and its loss, how results are trusted |
| [8. Harness](docs/08-harness.md) | Project files, plan and approve, stop and resume, gates, writing a stage |

---

## Presets

| Preset | Vocab | Layers | Heads | d | Context | Params |
|---|---|---|---|---|---|---|
| `debug` | 4,096 | 2 | 4 | 128 | 256 | 1.0M |
| `nano-10m` | 16,384 | 6 | 8 | 256 | 512 | 9.0M |
| `nano-25m` | 16,384 | 10 | 8 | 384 | 512 | 24.0M |
| `nano-50m` | 32,768 | 10 | 8 | 512 | 1,024 | 48.9M |
| `mini-500m` | 32,768 | 26 | 16 / 4 kv | 1,280 | 2,048 | 493.6M |

`python -m strabon.config` lists them. As a rule of thumb, a T4 trains
`nano-10m` in an hour, an RTX 4090 `nano-25m` and an A100 `nano-50m`.

Precision is chosen from the hardware: bf16 on Ampere and newer, fp16 with a
gradient scaler on older NVIDIA GPUs, fp32 on Apple GPUs and CPUs.

---

## Data

| Source | Content | Licence |
|---|---|---|
| `HuggingFaceFW/fineweb-2` (`tur_Latn`) | Filtered Turkish web text, 80% | ODC-By 1.0 |
| `wikimedia/wikipedia` (`20231101.tr`) | Turkish Wikipedia, 20% | CC BY-SA 4.0 |

Volume and range come from the web, sentence quality from Wikipedia. Both
licences allow commercial use; corpora that forbid it are not used. The
filters, among them a check that at least 3% of letters are specific to
Turkish (ç ğ ı ö ş ü), are explained in [chapter 4](docs/04-tokenization.md).

---

## Tests

Every suite runs offline. A tiny random model and a scripted teacher stand in
for the real ones:

```bash
pip install -r requirements-dev.txt
make -j4 check      # lint, docs and all seven suites, side by side
make hooks          # run it before every push
```

| Suite | Tests | Checks |
|---|---|---|
| `test_model` | 10 | initial loss of `ln V`, causality, overfitting one batch, RoPE norms |
| `test_tokenizer` | 7 | BPE training, the apostrophe rule, `%TR` |
| `test_data` | 16 | filters, deduplication, binary encoding |
| `test_train` | 12 | exact resume, `best.pt` kept, a benchmark that changes nothing |
| `test_harness` | 25 | plans, keys, gates, resume, refusals |
| `test_align` | 34 | losses against hand calculations, the sandbox, quality rules |
| `test_pipeline` | 9 | every post-training stage end to end |
| `test_docs` | 9 | links, drawings and the palette |

---

## What to expect

From pretraining at this scale: mostly grammatical Turkish and short
paragraphs that stay on topic. Not facts, reasoning or code: a 561M-parameter
model trained on 11.2B tokens scores 0.315 on MMLU, where guessing scores 0.25.

A usable assistant comes from post-training an open base model. That is what
the second part of this repository does.

---

## Roadmap

| Phase | Status | Description |
|---|---|---|
| 1. Pretraining pipeline | Done | Tokenizer, data, model, training loop, tests |
| 2. Scaling runs | Next | Systematic Chinchilla sweeps up to `nano-50m` |
| 3. Evaluation | Next | Turkish benchmarks, perplexity baselines |
| 4. Data quality | Next | Better filters, deduplication at scale |
| 5-7. Post-training | Pipeline done | Every stage runs end to end on a Mac; full GPU runs are next |

---

## Contributing and licence

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) before
opening a pull request. Code is MIT. Trained weights inherit the licences of
their data (FineWeb-2 ODC-By, Wikipedia CC BY-SA).

```bibtex
@misc{strabonnano2026,
  title        = {Strabon Nano: A Reproducible Turkish Language Model Training Pipeline},
  author       = {th3n3xtg3n3ration},
  year         = {2026},
  howpublished = {\url{https://github.com/th3n3xtg3n3ration/strabon-nano}},
  note         = {MIT licence}
}
```
