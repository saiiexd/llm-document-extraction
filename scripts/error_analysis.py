"""Step 6: sort every wrong field into one error category, and try one post-processing fix.

Examples:
  .venv/bin/python scripts/error_analysis.py --name qwen3-1.7b-base --split val
  .venv/bin/python scripts/error_analysis.py --all            # every predictions file present
  .venv/bin/python scripts/error_analysis.py --all --fix      # also try the fix (val first)

Reads:  results/predictions/<name>_<split>.jsonl  (raw outputs saved by evaluate.py; no model is run)
Writes: results/error_analysis/<name>_<split>.json  counts per field x category + every failure
        results/error_analysis/<name>_<split>.md    the same counts + 20 example failures
        results/error_analysis/<name>_<split>_fix.json  (with --fix) before/after exact match

Why categories: an exact-match score like "address X% exact" says how often the model fails, not why. Knowing whether it
cuts addresses short, adds extra text, or faces labels that are not even in the OCR text tells us
what to fix next and what is impossible to fix (label noise).
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from llm_document_extraction.data import FIELDS, label_in_text
from llm_document_extraction.metrics import normalise, parse_output, score_one, similarity

ROOT = Path(__file__).resolve().parents[1]
N_EXAMPLES = 20

# ---------------------------------------------------------------- is the gold value in the OCR?

# money-shaped only: a decimal part is required, so dates ("21-05-17"), quantities and invoice
# digits do not count as amounts printed on the receipt. Known gap: the minus sign is not read, so a
# negative total (rare, e.g. a refund) counts as gold_not_in_ocr
NUMBER = re.compile(r"\d[\d,]*\.\d+|\.\d+")


def numbers_in_text(text: str) -> set[str]:
    """Every amount in the OCR text, normalised like a total ("RM20.80" -> "20.80", ".20" -> "0.20").

    We cannot run normalise("total", whole_text): it would delete every non-digit and glue all
    numbers of the receipt into one. So we pull out the amount tokens first and normalise each.
    """
    return {normalise("total", tok) for tok in NUMBER.findall(text)}


def in_ocr(field: str, value: str, text: str) -> bool:
    """Does this value appear in the OCR text? If the gold value does not, the model cannot copy it.

    Text fields use data.label_in_text (ignores case and all spaces; the same check behind the
    "address in OCR text" figure in results/data_stats.json). Totals are compared as numbers.
    """
    if field == "total":
        return bool(value) and normalise("total", value) in numbers_in_text(text)
    return label_in_text(value, text)


# ---------------------------------------------------------------- one category per wrong field

DATE_NUMERIC = re.compile(r"(\d{1,4})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{2,4})")
DATE_MONTH_NAME = re.compile(r"(\d{1,2})\s*[/\-. ]?\s*([A-Z]{3})[A-Z]*\s*[/\-. ,]?\s*(\d{2,4})")
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def parse_date(value: str) -> tuple[int, int, int] | None:
    """Read a date as (day, month, 2-digit year) so "06/11/2017" and "6-11-17" compare equal.

    Handles d/m/y, y-m-d and "15 JUN 2018". Returns None when no date is found.
    """
    value = value.upper()
    m = DATE_NUMERIC.search(value)
    if m:
        a, b, c = (int(x) for x in m.groups())
        day, month, year = (c, b, a) if len(m.group(1)) == 4 else (a, b, c)
        return day, month, year % 100
    m = DATE_MONTH_NAME.search(value)
    if m and m.group(2) in MONTHS:
        return int(m.group(1)), MONTHS.index(m.group(2)) + 1, int(m.group(3)) % 100
    return None


def squash_punct(value: str) -> str:
    """Keep only letters and digits: "SELANGOR." and "SELANGOR" become the same string."""
    return re.sub(r"[^0-9A-Z]", "", value.upper())


def categorise(field: str, pred: str | None, gold: str, text: str) -> str:
    """Name the reason one field is wrong. pred is None when the whole output was not valid JSON.

    The checks run in this fixed order and the first match wins, so every failure gets exactly one
    category:
      1. invalid_json      the output could not be parsed, so no field exists
      2. empty_prediction  the model returned "" (checked early: "" is "contained" in every string)
      3. gold_not_in_ocr   the gold value is not in the OCR text: OCR error or label noise,
                           the model had nothing correct to copy
      then per field:
      total:   format (prediction is not a number), wrong_amount_picked (a number that IS on the
               receipt, e.g. subtotal, cash or change), amount_not_in_ocr (a number not on the receipt)
      date:    extra_text (gold date plus e.g. the time), format_mismatch (same day, other format),
               wrong_date
      company/address: punctuation_only (same letters and digits, e.g. a missing final "."),
               truncated (prediction is part of gold), extra_text (gold is part of prediction),
               partial_overlap (similarity >= 0.8), other
    """
    if pred is None:
        return "invalid_json"
    p, g = normalise(field, pred), normalise(field, gold)
    if p == "":
        return "empty_prediction"
    if not in_ocr(field, gold, text):
        return "gold_not_in_ocr"
    if field == "total":
        if not re.fullmatch(r"-?\d+\.\d\d", p):
            return "format"
        return "wrong_amount_picked" if p in numbers_in_text(text) else "amount_not_in_ocr"
    if field == "date":
        if g in p:
            return "extra_text"
        d = parse_date(p)
        return "format_mismatch" if d is not None and d == parse_date(g) else "wrong_date"
    if squash_punct(p) == squash_punct(g):
        return "punctuation_only"
    if p in g:
        return "truncated"
    if g in p:
        return "extra_text"
    return "partial_overlap" if similarity(p, g) >= 0.8 else "other"


# ---------------------------------------------------------------- analysis of one predictions file


def analyse(rows: list[dict], texts: dict[str, str]) -> dict:
    """Categorise every wrong field and compute how often the gold value appears verbatim in the OCR text.

    A field counts as wrong exactly when evaluate.py stored <field>_exact = false, so the totals
    here always match the metrics file.
    """
    counts = {f: Counter() for f in FIELDS}
    failures = []
    found = Counter()
    for row in rows:
        gold, text = json.loads(row["gold"]), texts[row["id"]]
        pred = parse_output(row["raw"])
        for f in FIELDS:
            found[f] += in_ocr(f, gold[f], text)
            if row[f"{f}_exact"]:
                continue
            p = pred[f] if pred else None
            cat = categorise(f, p, gold[f], text)
            counts[f][cat] += 1
            failures.append({"id": row["id"], "field": f, "category": cat, "pred": p, "gold": gold[f]})
    n = len(rows)
    return {
        "n": n,
        # % of receipts whose gold value is in the OCR text: the best a copy-only model can reach
        # Not a true upper bound: a model can still produce a gold value that is not verbatim in the OCR
        # (e.g. the fine-tuned model beat it on validation addresses). Key name kept for compatibility.
        "upper_bound_pct": {f: round(100 * found[f] / n, 1) for f in FIELDS},
        "n_wrong": {f: sum(counts[f].values()) for f in FIELDS},
        "counts": {f: dict(counts[f].most_common()) for f in FIELDS},
        "failures": failures,
    }


def cell(value: str | None, width: int = 120) -> str:
    """Make a value safe and short for a markdown table cell."""
    value = "(invalid JSON)" if value is None else value or '""'
    value = " ".join(value.split()).replace("|", "\\|")  # a newline would break the table row
    return value if len(value) <= width else value[: width - 3] + "..."


def to_markdown(name: str, split: str, result: dict) -> str:
    """Short report: gold-in-OCR rate, a field x category count table, and the first few failures."""
    cats = sorted({c for f in FIELDS for c in result["counts"][f]})
    lines = [
        f"# Error analysis: {name} on {split} ({result['n']} receipts)",
        "",
        "Generated by `scripts/error_analysis.py` from the saved predictions; do not edit by hand.",
        "Each wrong field gets exactly one category (rules and their order: docstring of `categorise`).",
        "",
        "## Gold value found verbatim in the OCR text (not a strict upper bound)",
        "",
        "| " + " | ".join(FIELDS) + " |",
        "|" + "---|" * len(FIELDS),
        "| " + " | ".join(f"{result['upper_bound_pct'][f]}%" for f in FIELDS) + " |",
        "",
        "## Wrong fields by category",
        "",
        "| category | " + " | ".join(FIELDS) + " |",
        "|---|" + "---|" * len(FIELDS),
    ]
    for c in cats:
        lines.append(f"| {c} | " + " | ".join(str(result["counts"][f].get(c, 0)) for f in FIELDS) + " |")
    lines.append("| **total wrong** | " + " | ".join(str(result["n_wrong"][f]) for f in FIELDS) + " |")
    shown = result["failures"][:N_EXAMPLES]
    lines += ["", f"## First {len(shown)} of {len(result['failures'])} failures", "",
              "| id | field | category | prediction | gold |", "|---|---|---|---|---|"]
    for x in shown:
        lines.append(f"| {x['id']} | {x['field']} | {x['category']} | {cell(x['pred'])} | {cell(x['gold'])} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the one fix we try

# A company registration number at the end of the name: "(519537-X)", "(139386 X)", "BHD(728384-M)".
REG_NUMBER = re.compile(r"\s*\(\s*\d{4,}\s*-?\s*[A-Z]\s*\)\s*$")


def strip_registration_number(company: str) -> str:
    """Remove a trailing company registration number from the company name.

    Why this rule: the TRAIN labels never include the registration number in the company name, even
    though many train receipts print one next to it (train_convention() counts both and the counts
    are saved in the _fix.json). So it is a labelling convention, and the base models break it often.
    The rule never looks at the gold label of the receipt being fixed.
    """
    return REG_NUMBER.sub("", company)


def train_convention(root: Path = ROOT) -> dict:
    """The evidence for the fix, computed from train only: how often labels vs OCR contain a reg. number."""
    rows = load_jsonl(root / "data/processed/train.jsonl")
    # same pattern for labels and OCR, anywhere in the string (not only at the end), so the two
    # counts are comparable and "0 labels" really means no label contains one
    printed = re.compile(r"\(\s*\d{4,}\s*-?\s*[A-Z]\s*\)")
    return {
        "train_receipts": len(rows),
        "train_labels_with_reg_number": sum(bool(printed.search(json.loads(r["target"])["company"]))
                                            for r in rows),
        "train_ocr_texts_with_reg_number": sum(bool(printed.search(r["text"])) for r in rows),
    }


def apply_fix(raw: str) -> str:
    """Return the raw output with only the company field post-processed. Invalid JSON is left alone."""
    pred = parse_output(raw)
    if pred is None:
        return raw
    pred["company"] = strip_registration_number(pred["company"])
    return json.dumps(pred, ensure_ascii=False)


def fix_report(rows: list[dict]) -> dict:
    """Re-score every saved output before and after the fix, with metrics.score_one (unchanged).

    "before" is re-computed from the raw outputs, not copied, so it doubles as a check that this
    re-scoring path gives the same numbers as evaluate.py. Fixed/broken counts show whether the
    rule ever turns a correct answer wrong, which a net number would hide.
    """
    n = len(rows)
    report = {"n": n, "fields": {}}
    before_all, after_all = [], []
    for row in rows:
        gold = json.loads(row["gold"])
        before_all.append(score_one(row["raw"], gold))
        after_all.append(score_one(apply_fix(row["raw"]), gold))
    for f in FIELDS:
        b = [s[f"{f}_exact"] for s in before_all]
        a = [s[f"{f}_exact"] for s in after_all]
        report["fields"][f] = {
            "before_exact_pct": round(100 * sum(b) / n, 1),
            "after_exact_pct": round(100 * sum(a) / n, 1),
            "fixed": sum(not x and y for x, y in zip(b, a)),
            "broken": sum(x and not y for x, y in zip(b, a)),
        }
    net = sum(v["fixed"] - v["broken"] for v in report["fields"].values())
    report["net_fields_gained"] = net
    report["helps"] = net > 0
    return report


# ---------------------------------------------------------------- command line


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def run_one(name: str, split: str, root: Path = ROOT, fix: bool = False) -> dict | None:
    """Analyse one predictions file. Returns None (and says "not run") if the file does not exist."""
    pred_path = root / f"results/predictions/{name}_{split}.jsonl"
    if not pred_path.exists():
        print(f"{name} {split}: not run (no {pred_path.relative_to(root)})")
        return None
    rows = load_jsonl(pred_path)
    texts = {r["id"]: r["text"] for r in load_jsonl(root / f"data/processed/{split}.jsonl")}
    out_dir = root / "results/error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {"name": name, "split": split, **analyse(rows, texts)}
    (out_dir / f"{name}_{split}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (out_dir / f"{name}_{split}.md").write_text(to_markdown(name, split, result))
    print(f"{name} {split}: n={result['n']}  gold in OCR {result['upper_bound_pct']}")
    for f in FIELDS:
        print(f"  {f:8} wrong {result['n_wrong'][f]:3}  {result['counts'][f]}")

    if fix:
        run_fix(name, split, rows, out_dir, root)
    return result


def run_fix(name: str, split: str, rows: list[dict], out_dir: Path, root: Path) -> None:
    """Try the fix. On val: always. On test: only if the val report for the same model says it helped.

    This is the rule that keeps test honest: the decision to use the fix is made on val, and test
    is only used to report the effect of a decision already taken.
    """
    if split == "test":
        val_fix = out_dir / f"{name}_val_fix.json"
        if not val_fix.exists() or not json.loads(val_fix.read_text())["helps"]:
            print("  fix: NOT applied to test (val fix report missing or the fix did not help on val)")
            return
    report = {"name": name, "split": split,
              "fix": "strip trailing company registration number, e.g. ' (519537-X)'",
              "note": ("Rule chosen after reading the base models' val failures and justified by the "
                       "train labels (no registration numbers). Because val was looked at, the val gain "
                       "is optimistic. Test gets the fix only if it helped this model on val."),
              "train_convention": train_convention(root) if (root / "data/processed/train.jsonl").exists() else None,
              **fix_report(rows)}
    metrics_path = root / f"results/metrics/{name}_{split}.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        report["before_matches_metrics_file"] = all(
            report["fields"][f]["before_exact_pct"] == metrics[f"{f}_exact_pct"] for f in FIELDS)
    (out_dir / f"{name}_{split}_fix.json").write_text(json.dumps(report, indent=2))
    for f in FIELDS:
        v = report["fields"][f]
        print(f"  fix {f:8} {v['before_exact_pct']:5} -> {v['after_exact_pct']:5}  "
              f"(fixed {v['fixed']}, broken {v['broken']})")
    print(f"  fix helps on {split}: {report['helps']}  "
          f"(before matches metrics file: {report.get('before_matches_metrics_file', 'no metrics file')})")


def all_prediction_files(root: Path = ROOT) -> list[tuple[str, str]]:
    """(name, split) for every full predictions file, val before test. Skips _firstN smoke tests."""
    found = []
    for path in (root / "results/predictions").glob("*.jsonl"):
        m = re.fullmatch(r"(.+)_(val|test)", path.stem)
        if m:
            found.append((m.group(1), m.group(2)))
    return sorted(found, key=lambda x: (x[1] != "val", x[0]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="system name used in result files, e.g. qwen3-1.7b-base")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--all", action="store_true", help="every predictions file present")
    ap.add_argument("--fix", action="store_true", help="also re-score with the post-processing fix")
    args = ap.parse_args()
    if not args.all and not args.name:
        ap.error("give --name or --all")

    jobs = all_prediction_files() if args.all else [(args.name, args.split)]
    for name, split in jobs:
        run_one(name, split, fix=args.fix)


if __name__ == "__main__":
    main()
