#!/usr/bin/env bash
# Step 4 -> 5: score the fine-tuned adapters on the validation set to choose which one goes to test.
# Base is loaded in 4-bit, exactly as during training (the adapter was learned on the NF4 base).
set -euo pipefail
cd "$(dirname "$0")/.."
A=models/qwen3-1.7b-qlora
uv run python scripts/evaluate.py --name qwen3-1.7b-qlora --hf Qwen/Qwen3-1.7B --adapter $A --load-4bit --split val
# Not run on 2026-11-27 (time); the epoch was chosen on validation loss instead, see DECISIONS.md:
# uv run python scripts/evaluate.py --name qwen3-1.7b-qlora-ep1 --hf Qwen/Qwen3-1.7B --adapter $A/checkpoints/checkpoint-36 --load-4bit --split val
# uv run python scripts/evaluate.py --name qwen3-1.7b-qlora-ep2 --hf Qwen/Qwen3-1.7B --adapter $A/checkpoints/checkpoint-72 --load-4bit --split val
