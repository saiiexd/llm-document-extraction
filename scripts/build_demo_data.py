"""Build the data file behind the web demo (static/demo_data.json).

The demo page never scores anything itself: every number and every right/wrong mark comes from
files the evaluation already wrote (results/metrics, results/predictions, results/error_analysis).
This script only joins them with the receipt OCR text, so the page cannot disagree with RESULTS.md.

Run after evaluate.py / error_analysis.py:
  uv run python scripts/build_demo_data.py            # with OCR text (needs data/processed/test.jsonl)
  uv run python scripts/build_demo_data.py --no-text  # public build: labels and predictions only

--no-text is what the hosted page uses: the OCR text comes from a dataset copy whose licence is not
stated, so it is not republished. Gold labels are then read from the prediction files, which store them.
"""

import argparse
import json
from pathlib import Path

from llm_document_extraction.data import FIELDS
from llm_document_extraction.metrics import parse_output

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "llm_document_extraction" / "static" / "demo_data.json"

# Display order and labels. "base" / "finetuned" are the two systems the before/after view compares.
SYSTEMS = [
    ("qwen3-1.7b-qlora", "Qwen3-1.7B fine-tuned (QLoRA)", "finetuned"),
    ("qwen3-1.7b-base", "Qwen3-1.7B base", "base"),
    ("qwen3-4b-ollama", "Qwen3-4B (Ollama, 4-bit)", "other"),
    ("qwen3-0.6b-base", "Qwen3-0.6B base", "other"),
]
METRIC_KEYS = ["n", "field_accuracy_pct", "all_fields_exact_pct", "valid_json_pct", "latency_s_median",
               "peak_vram_mb", "gpu_mem_clock_mhz_min", "load_4bit"] + [f"{f}_exact_pct" for f in FIELDS]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def receipts_from_predictions(predictions: list[dict]) -> list[dict]:
    """Receipt list without OCR text, for the public build: id + gold label as stored by evaluate.py."""
    return [{"id": p["id"], "text": None, "target": p["gold"]} for p in predictions]


def build(receipts: list[dict], predictions: dict[str, list[dict]], metrics: dict[str, dict],
          errors: dict[str, list[dict]], training: dict) -> dict:
    """Join everything by receipt id. Fails loudly if a prediction file does not cover every receipt."""
    systems = []
    for key, label, role in SYSTEMS:
        m = metrics[key]
        systems.append({"key": key, "label": label, "role": role,
                        "engine": "Ollama (llama.cpp)" if "ollama" in key else "transformers",
                        "metrics": {k: m.get(k) for k in METRIC_KEYS}})

    by_system = {key: {p["id"]: p for p in predictions[key]} for key, _, _ in SYSTEMS}
    categories = {key: {(e["id"], e["field"]): e["category"] for e in errors.get(key, [])} for key, _, _ in SYSTEMS}

    rows = []
    for r in receipts:
        preds = {}
        for key, _, _ in SYSTEMS:
            p = by_system[key].get(r["id"])
            if p is None:
                raise KeyError(f"{key} has no prediction for receipt {r['id']}")
            fields = parse_output(p["raw"])
            preds[key] = {
                "fields": fields,
                "raw": None if fields else p["raw"],  # raw text only matters when parsing failed
                "exact": {f: p[f"{f}_exact"] for f in FIELDS},  # computed by evaluate.py, not here
                "errors": {f: categories[key][(r["id"], f)] for f in FIELDS if (r["id"], f) in categories[key]},
            }
        gold = r["target"] if isinstance(r["target"], dict) else json.loads(r["target"])
        rows.append({"id": r["id"], "text": r["text"], "gold": gold, "preds": preds})

    return {"generated_by": "scripts/build_demo_data.py", "split": "test", "fields": list(FIELDS),
            "training": {k: training.get(k) for k in ("base_model", "train_minutes", "peak_vram_mb")},
            "systems": systems, "receipts": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-text", action="store_true", help="leave out the receipt OCR text (public build)")
    args = ap.parse_args()

    results = ROOT / "results"
    keys = [k for k, _, _ in SYSTEMS]
    predictions = {k: read_jsonl(results / "predictions" / f"{k}_test.jsonl") for k in keys}
    if args.no_text:
        receipts = receipts_from_predictions(predictions[SYSTEMS[0][0]])
    else:
        receipts = read_jsonl(ROOT / "data" / "processed" / "test.jsonl")
    data = build(
        receipts=receipts,
        predictions=predictions,
        metrics={k: json.loads((results / "metrics" / f"{k}_test.json").read_text()) for k in keys},
        errors={k: json.loads((results / "error_analysis" / f"{k}_test.json").read_text())["failures"] for k in keys},
        training=json.loads((results / "logs" / "training_log_qwen3-1.7b-qlora.json").read_text()),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {args.out}: {len(data['receipts'])} receipts, {'no ' if args.no_text else ''}OCR text, "
          f"{args.out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
