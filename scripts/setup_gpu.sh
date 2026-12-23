#!/usr/bin/env bash
# Prepares a Linux machine with an NVIDIA GPU (a Google Cloud VM or a Colab terminal).
# It installs into two environments inside this folder and trains nothing:
# vLLM pins its own library versions, so it lives apart from the training code.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v nvidia-smi >/dev/null || { echo "no NVIDIA GPU here; choose a GPU machine first" >&2; exit 1; }
memory=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
config=configs/gpu-l4.json
[ "$memory" -ge 39000 ] && config=configs/gpu-a100.json
[ "$memory" -lt 22000 ] && { echo "this GPU has ${memory} MB; at least 24 GB is needed" >&2; exit 1; }

free_gb=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
[ "$free_gb" -lt 150 ] && echo "warning: ${free_gb} GB free; every stage keeps a whole model, 150 GB is comfortable" >&2

command -v uv >/dev/null || python3 -m pip install --quiet uv
[ -d .venv ] || uv venv --python 3.12 .venv
[ -d .venv-vllm ] || uv venv --python 3.12 .venv-vllm
uv pip install --python .venv/bin/python -r requirements-align.txt
uv pip install --python .venv-vllm/bin/python vllm

make check PYTHON=.venv/bin/python
.venv/bin/python -m strabon.harness plan "$config"
echo
echo "Ready. Approve the plan above with:"
echo "  .venv/bin/python -m strabon.harness apply $config --allow-download --approve <plan id>"
echo "Run it inside tmux, so a lost connection does not end it. A cut run resumes."
