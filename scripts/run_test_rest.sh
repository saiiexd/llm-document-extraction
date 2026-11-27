#!/usr/bin/env bash
# Rerun of the last two test systems after Ollama was OOM-killed during scripts/run_test.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/evaluate.py --name qwen3-4b-ollama --ollama qwen3:4b-instruct --split test
ollama stop qwen3:4b-instruct
uv run python scripts/evaluate.py --name qwen3-0.6b-base --hf Qwen/Qwen3-0.6B --split test
