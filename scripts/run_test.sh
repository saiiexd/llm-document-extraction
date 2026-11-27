#!/usr/bin/env bash
# Step 5: the one final run on the 347 test receipts. Systems run one after another (one GPU).
# Usage: scripts/run_test.sh <adapter dir chosen on val>
set -euo pipefail
cd "$(dirname "$0")/.."
ADAPTER=${1:?adapter chosen on val}
uv run python scripts/evaluate.py --name qwen3-1.7b-qlora --hf Qwen/Qwen3-1.7B --adapter "$ADAPTER" --load-4bit --split test
uv run python scripts/evaluate.py --name qwen3-1.7b-base --hf Qwen/Qwen3-1.7B --split test
uv run python scripts/evaluate.py --name qwen3-4b-ollama --ollama qwen3:4b-instruct --split test
ollama stop qwen3:4b-instruct
uv run python scripts/evaluate.py --name qwen3-0.6b-base --hf Qwen/Qwen3-0.6B --split test
