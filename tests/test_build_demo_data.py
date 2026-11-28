"""build_demo_data.py must only join saved results: right/wrong flags and error categories come from
the evaluation files unchanged, and a missing prediction fails loudly. Tiny fake inputs; no data/ needed."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_demo_data.py"
spec = importlib.util.spec_from_file_location("build_demo_data", SCRIPT)
build_demo_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_demo_data)

FIELDS = ["company", "date", "address", "total"]
GOLD = {"company": "ACME SDN BHD", "date": "01/01/2019", "address": "JALAN 1", "total": "9.00"}
KEYS = [k for k, _, _ in build_demo_data.SYSTEMS]


def pred(rid, raw, exact):
    return {"id": rid, "raw": raw, **{f"{f}_exact": exact[f] for f in FIELDS}}


def inputs(drop_prediction_for=None):
    receipts = [{"id": "R1", "text": "ACME SDN BHD\nTOTAL 9.00", "target": GOLD}]
    good = json.dumps(GOLD)
    exact_all = {f: True for f in FIELDS}
    # The flags deliberately disagree with the raw text for one system: the builder must copy the
    # saved flags, not re-score.
    predictions = {k: [pred("R1", good, exact_all)] for k in KEYS}
    predictions["qwen3-1.7b-base"] = [pred("R1", "not json", {f: False for f in FIELDS})]
    predictions["qwen3-0.6b-base"] = [pred("R1", good, {**exact_all, "total": False})]
    if drop_prediction_for:
        predictions[drop_prediction_for] = []
    metrics = {k: {"n": 1, "field_accuracy_pct": 50.0, "load_4bit": k.endswith("qlora")} for k in KEYS}
    errors = {"qwen3-0.6b-base": [{"id": "R1", "field": "total", "category": "wrong_amount_picked"}]}
    training = {"base_model": "Qwen/Qwen3-1.7B", "train_minutes": 1.0, "peak_vram_mb": 10, "history": [1, 2]}
    return receipts, predictions, metrics, errors, training


def test_joins_saved_results_without_rescoring():
    data = build_demo_data.build(*inputs())
    r = data["receipts"][0]
    assert r["gold"] == GOLD and r["text"].startswith("ACME")
    assert r["preds"]["qwen3-1.7b-qlora"]["fields"] == GOLD
    assert r["preds"]["qwen3-1.7b-qlora"]["raw"] is None          # parsed fine, raw not needed
    assert r["preds"]["qwen3-1.7b-base"]["fields"] is None         # unparseable output kept as raw
    assert r["preds"]["qwen3-1.7b-base"]["raw"] == "not json"
    assert r["preds"]["qwen3-0.6b-base"]["exact"]["total"] is False  # saved flag copied as is
    assert r["preds"]["qwen3-0.6b-base"]["errors"] == {"total": "wrong_amount_picked"}
    assert data["training"] == {"base_model": "Qwen/Qwen3-1.7B", "train_minutes": 1.0, "peak_vram_mb": 10}
    assert [s["key"] for s in data["systems"]] == KEYS
    assert {s["role"] for s in data["systems"]} >= {"base", "finetuned"}


def test_missing_prediction_fails_loudly():
    with pytest.raises(KeyError, match="qwen3-4b-ollama"):
        build_demo_data.build(*inputs(drop_prediction_for="qwen3-4b-ollama"))


def test_public_build_has_no_text_and_takes_gold_from_predictions():
    receipts, predictions, metrics, errors, training = inputs()
    for k in KEYS:  # evaluate.py stores the gold label as a JSON string next to each prediction
        for p in predictions[k]:
            p["gold"] = json.dumps(GOLD)
    public = build_demo_data.receipts_from_predictions(predictions["qwen3-1.7b-qlora"])
    data = build_demo_data.build(public, predictions, metrics, errors, training)
    r = data["receipts"][0]
    assert r["text"] is None and r["gold"] == GOLD
