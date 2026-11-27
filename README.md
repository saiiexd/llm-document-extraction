# Document Information Extraction using Fine-Tuned LLM (QLoRA)

Fine-tuning a small open LLM to extract structured fields (company, date, address, total) from
scanned-receipt text, and measuring how close it gets to a larger model at a fraction of the cost.

**Status:** setup only. No experiments run yet. Every number in this README will come from a real run.

## Problem

Businesses process large volumes of receipts and invoices. Large LLMs extract fields well but are
slow and expensive, and send data to third parties. Can a small model fine-tuned with QLoRA, running
on a 6 GB laptop GPU, do the job well enough?

## Approach (planned)

1. **Data:** SROIE (ICDAR 2019), about 1,000 scanned receipts with OCR text and 4 labelled fields.
2. **Baselines:** the small base model (no fine-tuning) and qwen3:4b via Ollama, both prompted to return JSON.
3. **Fine-tune:** Qwen3 0.6B / 1.7B with QLoRA (`transformers` + `peft` + `bitsandbytes`).
4. **Evaluate:** per-field exact match, valid-JSON rate, latency per receipt, peak GPU memory; error analysis on failures.
5. **Serve:** FastAPI endpoint; model published on the Hugging Face Hub.

## Results

_To be filled from experiments._

| System | Field accuracy | Valid JSON | Latency / receipt | Peak VRAM |
|---|---|---|---|---|
| Base model | – | – | – | – |
| Fine-tuned | – | – | – | – |
| qwen3:4b | – | – | – | – |

## Setup

```bash
uv sync                      # creates .venv with all dependencies
uv run python -c "import torch; print(torch.cuda.is_available())"
uv run jupyter lab           # notebooks/
```

## Layout

```
data/raw/        original dataset (not committed)
data/processed/  train/test files in JSON format (not committed)
src/llm_document_extraction/ reusable code (data loading, prompts, metrics)
scripts/         entry points: prepare data, train, evaluate, serve
notebooks/       exploration and learning
results/         metrics tables and charts (committed)
models/          trained adapters (not committed; published to HF Hub)
tests/           pytest tests
DECISIONS.md     why each choice was made
```

## Limitations

_To be written honestly after the experiments._
