#!/usr/bin/env bash
# Step 3: zero-shot baselines on the validation set, run one after another (they share one GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/evaluate.py --name qwen3-0.6b-base --hf Qwen/Qwen3-0.6B
uv run python scripts/evaluate.py --name qwen3-1.7b-base --hf Qwen/Qwen3-1.7B
uv run python scripts/evaluate.py --name qwen3-4b-ollama --ollama qwen3:4b-instruct
ollama stop qwen3:4b-instruct   # free ~2.5 GB of VRAM for training
