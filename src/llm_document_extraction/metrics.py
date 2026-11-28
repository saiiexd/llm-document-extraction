"""Scoring model outputs against gold labels.

Written and tested BEFORE any model is run, so the metric cannot be adjusted to flatter a model.

Main metric: per-field exact match after light normalisation (case, extra spaces, currency/commas
in totals). This mirrors how SROIE Task 3 is usually scored: a field is right or wrong.
Secondary metric: character similarity (0-1), which shows "almost right" answers, mostly useful
for long fields like address.
"""

import json
import re
from difflib import SequenceMatcher

from llm_document_extraction.data import FIELDS


def parse_output(raw: str) -> dict | None:
    """Extract the JSON object from a model's raw text. Returns None if there is no valid one.

    Models sometimes wrap JSON in ```json fences or add a sentence; we take everything from the first
    "{" to the last "}" (greedy match), so a single object with nested braces stays whole.
    Valid means: parses as JSON, is an object, and has all 4 fields.
    """
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not all(f in obj for f in FIELDS):
        return None
    return {f: "" if obj[f] is None else str(obj[f]) for f in FIELDS}


def normalise(field: str, value: str) -> str:
    value = " ".join(value.upper().split())
    if field == "total":
        number = re.sub(r"[^0-9.\-]", "", value.replace(",", ""))
        try:
            return f"{float(number):.2f}"
        except ValueError:
            return value
    if field == "address":
        # "JALAN 1 , TAMAN" and "JALAN 1, TAMAN" are the same address
        value = re.sub(r"\s*([,.])\s*", r"\1 ", value).strip()
    return value


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def score_one(raw_output: str, gold: dict) -> dict:
    """Score one model output against one gold label dict."""
    pred = parse_output(raw_output)
    result = {"valid_json": pred is not None}
    for f in FIELDS:
        p = normalise(f, pred[f]) if pred else ""
        g = normalise(f, gold[f])
        result[f"{f}_exact"] = pred is not None and p == g
        result[f"{f}_sim"] = similarity(p, g) if pred else 0.0
    result["all_exact"] = all(result[f"{f}_exact"] for f in FIELDS)
    return result


def summarise(scores: list[dict]) -> dict:
    """Aggregate per-receipt scores into percentages."""
    n = len(scores)
    pct = lambda key: round(100 * sum(s[key] for s in scores) / n, 1)
    out = {"n": n, "valid_json_pct": pct("valid_json")}
    for f in FIELDS:
        out[f"{f}_exact_pct"] = pct(f"{f}_exact")
        out[f"{f}_sim_mean"] = round(sum(s[f"{f}_sim"] for s in scores) / n, 3)
    out["field_accuracy_pct"] = round(sum(out[f"{f}_exact_pct"] for f in FIELDS) / len(FIELDS), 1)
    out["all_fields_exact_pct"] = pct("all_exact")
    return out
