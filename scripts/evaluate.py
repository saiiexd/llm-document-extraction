"""Run one system on one split and score it.

Examples:
  uv run python scripts/evaluate.py --name qwen3-1.7b-base --hf Qwen/Qwen3-1.7B
  uv run python scripts/evaluate.py --name qwen3-4b-ollama --ollama qwen3:4b-instruct
  uv run python scripts/evaluate.py --name qwen3-1.7b-qlora --hf Qwen/Qwen3-1.7B --adapter models/qwen3-1.7b-qlora --load-4bit

Writes:
  results/predictions/<name>_<split>.jsonl   every raw output + its scores (for error analysis)
  results/metrics/<name>_<split>.json        summary numbers

Use --split val while developing. --split test is for the single final run only.
"""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

from llm_document_extraction.metrics import score_one, summarise

ROOT = Path(__file__).resolve().parents[1]


def gpu_mem_clock_mhz() -> int | None:
    """Current GPU memory clock. Yesterday the GPU was stuck at 810 of 7001 MHz, so every run
    records this: latency is only comparable between runs made at full clock."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.mem", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label for this system in result files")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", help="Hugging Face model id")
    src.add_argument("--ollama", help="Ollama model name")
    ap.add_argument("--adapter", help="path to a LoRA adapter (with --hf)")
    ap.add_argument("--load-4bit", action="store_true", help="load the HF model in 4-bit")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limit", type=int, help="only the first N receipts (quick smoke test)")
    args = ap.parse_args()

    records = [json.loads(l) for l in (ROOT / f"data/processed/{args.split}.jsonl").open()]
    records = records[: args.limit] if args.limit else records

    if args.hf:
        from llm_document_extraction.inference import HFExtractor
        extractor = HFExtractor(args.hf, adapter=args.adapter, load_4bit=args.load_4bit)
        torch.cuda.reset_peak_memory_stats()
    else:
        from llm_document_extraction.inference import OllamaExtractor
        extractor = OllamaExtractor(args.ollama)

    extractor(records[0]["text"])  # warm-up call, not timed (first call includes one-off setup)

    rows, latencies, clocks = [], [], []
    for i, rec in enumerate(records, 1):
        start = time.perf_counter()
        raw = extractor(rec["text"])
        latencies.append(time.perf_counter() - start)
        scores = score_one(raw, json.loads(rec["target"]))
        rows.append({"id": rec["id"], "raw": raw, "gold": rec["target"], **scores})
        if i % 10 == 0 or i == len(records):
            clocks.append(gpu_mem_clock_mhz())
            done = summarise(rows)
            print(f"{i}/{len(records)}  field acc {done['field_accuracy_pct']}%  valid JSON {done['valid_json_pct']}%")

    summary = {
        "name": args.name, "split": args.split,
        "model": args.hf or args.ollama, "adapter": args.adapter, "load_4bit": args.load_4bit,
        **summarise(rows),
        "latency_s_median": round(statistics.median(latencies), 2),
        "latency_s_mean": round(statistics.mean(latencies), 2),
        "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20 if args.hf else None,
        # sampled every 10 receipts while the model was generating; min shows any throttling
        "gpu_mem_clock_mhz_min": min((c for c in clocks if c), default=None),
    }
    for sub in ("predictions", "metrics"):
        (ROOT / "results" / sub).mkdir(parents=True, exist_ok=True)
    suffix = f"{args.name}_{args.split}" + (f"_first{args.limit}" if args.limit else "")
    with (ROOT / f"results/predictions/{suffix}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (ROOT / f"results/metrics/{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
