"""Step 1: download SROIE and write train / val / test JSONL files.

Run:  uv run python scripts/prepare_data.py

Two sources, both pinned to an exact revision so results are reproducible:
  - LABELS from jsdnrs/ICDAR2019-SROIE (CC-BY-4.0). It includes corrections to the original labels.
  - OCR TEXT from the original SROIE box files (mirrored in ryanznie/SROIE_2019_with_labels).
    The jsdnrs copy's "words" column cuts every OCR line at its first comma, which deletes
    most of each address. See DECISIONS.md.

Outputs:
  data/raw/                 downloaded files (not committed)
  data/processed/*.jsonl    one example per line: {"id", "text", "target"}
  results/data_stats.json   dataset statistics (committed)

Split rule: the official test set is never touched until the final evaluation. A validation
set carved out of the official training set is used to compare prompts and training settings.
"""

import json
import random
import statistics
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer

from llm_document_extraction.data import FIELDS, label_in_text, make_record, parse_box_file

LABELS_REPO = "jsdnrs/ICDAR2019-SROIE"
LABELS_REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"
OCR_REPO = "ryanznie/SROIE_2019_with_labels"
OCR_REVISION = "025f55e2fecc53f0c937cd06272c36f990816c89"
TOKENIZER = "Qwen/Qwen3-1.7B"  # same tokenizer family as the models we will train
VAL_FRACTION = 0.10
SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, RESULTS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "results"


def load_split(split: str, ocr_root: Path) -> list[dict]:
    path = hf_hub_download(
        LABELS_REPO, f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset", revision=LABELS_REVISION, local_dir=RAW,
    )
    # Read only the columns we need; skipping "image" avoids decoding ~1,000 JPEGs.
    labels = pd.read_parquet(path, columns=["key", "entities"])
    records, missing = [], []
    for row in labels.itertuples():
        box = ocr_root / split / "box" / f"{row.key}.txt"
        if not box.exists():
            missing.append(row.key)
            continue
        words = parse_box_file(box.read_text(encoding="utf-8", errors="replace"))
        records.append(make_record(row.key, words, dict(row.entities)))
    if missing:
        print(f"{split}: skipped {len(missing)} receipts with no original OCR file")
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stats(records: list[dict], tokenizer) -> dict:
    lengths = [len(tokenizer(r["text"] + r["target"])["input_ids"]) for r in records]
    targets = [json.loads(r["target"]) for r in records]
    return {
        "n": len(records),
        "tokens_text_plus_target": {
            "mean": round(statistics.mean(lengths)),
            "p95": sorted(lengths)[int(0.95 * (len(lengths) - 1))],
            "max": max(lengths),
        },
        # % of receipts where each gold value appears verbatim in the OCR text
        "label_found_in_text_pct": {
            f: round(100 * sum(label_in_text(t[f], r["text"]) for t, r in zip(targets, records)) / len(records), 1)
            for f in FIELDS
        },
        "empty_label_pct": {
            f: round(100 * sum(not t[f] for t in targets) / len(records), 1) for f in FIELDS
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    ocr_root = Path(snapshot_download(
        OCR_REPO, repo_type="dataset", revision=OCR_REVISION,
        allow_patterns=["train/box/*", "test/box/*"], local_dir=RAW / "sroie_original",
    ))
    official_train, test = load_split("train", ocr_root), load_split("test", ocr_root)

    rng = random.Random(SEED)
    shuffled = official_train[:]
    rng.shuffle(shuffled)
    n_val = round(VAL_FRACTION * len(shuffled))
    val, train = shuffled[:n_val], shuffled[n_val:]

    for name, recs in [("train", train), ("val", val), ("test", test)]:
        write_jsonl(recs, OUT / f"{name}.jsonl")

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    report = {
        "labels": {"repo": LABELS_REPO, "revision": LABELS_REVISION},
        "ocr_text": {"repo": OCR_REPO, "revision": OCR_REVISION},
        "tokenizer": TOKENIZER, "seed": SEED,
        "splits": {name: stats(recs, tok) for name, recs in [("train", train), ("val", val), ("test", test)]},
    }
    (RESULTS / "data_stats.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nExample record:\n{json.dumps(train[0], indent=2, ensure_ascii=False)[:1500]}")


if __name__ == "__main__":
    main()
