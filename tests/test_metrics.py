import json
from pathlib import Path

import pytest

from llm_document_extraction.metrics import normalise, parse_output, score_one, summarise
from llm_document_extraction.prompts import build_messages

GOLD = {"company": "BOOK TA .K (TAMAN DAYA) SDN BHD", "date": "25/12/2018",
        "address": "NO.53 55,57 & 59, JALAN SAGU 18, TAMAN DAYA", "total": "9.00"}


def test_parse_output_handles_fences_and_extra_text():
    raw = 'Sure!\n```json\n{"company": "A", "date": "1", "address": "B", "total": "2"}\n```'
    assert parse_output(raw) == {"company": "A", "date": "1", "address": "B", "total": "2"}


def test_parse_output_rejects_broken_or_incomplete_json():
    assert parse_output('{"company": "A", "date": ') is None
    assert parse_output('{"company": "A"}') is None
    assert parse_output("no json here") is None


def test_parse_output_converts_null_and_numbers_to_strings():
    assert parse_output('{"company": null, "date": "", "address": "", "total": 9}')["total"] == "9"


def test_normalise_total_ignores_currency_and_format():
    assert normalise("total", "RM 1,234.5") == normalise("total", "1234.50") == "1234.50"


def test_normalise_ignores_case_and_spacing():
    assert normalise("company", "book  ta .k") == "BOOK TA .K"
    assert normalise("address", "JALAN SAGU 18 , TAMAN") == normalise("address", "JALAN SAGU 18, TAMAN")


def test_score_one_exact_and_partial():
    raw = '{"company": "BOOK TA .K (TAMAN DAYA) SDN BHD", "date": "25/12/2018", "address": "NO.53", "total": "RM9.00"}'
    s = score_one(raw, GOLD)
    assert s["valid_json"] and s["company_exact"] and s["date_exact"] and s["total_exact"]
    assert not s["address_exact"] and 0 < s["address_sim"] < 1
    assert not s["all_exact"]


def test_invalid_output_scores_zero():
    s = score_one("I cannot help", GOLD)
    assert not s["valid_json"] and not s["total_exact"] and s["total_sim"] == 0.0


def test_summarise_percentages():
    good = score_one('{"company": "BOOK TA .K (TAMAN DAYA) SDN BHD", "date": "25/12/2018", '
                     '"address": "NO.53 55,57 & 59, JALAN SAGU 18, TAMAN DAYA", "total": "9.00"}', GOLD)
    bad = score_one("nothing", GOLD)
    summary = summarise([good, bad])
    assert summary["valid_json_pct"] == 50.0 and summary["all_fields_exact_pct"] == 50.0
    assert summary["field_accuracy_pct"] == 50.0


def test_prompt_contains_receipt_and_rules():
    msgs = build_messages("SHOP\nTOTAL 9.00")
    assert msgs[0]["role"] == "system" and "JSON" in msgs[0]["content"]
    assert msgs[1]["content"].endswith("SHOP\nTOTAL 9.00")


def test_every_gold_label_scores_perfectly_against_itself():
    # DECISIONS.md claims the metric gives the gold labels 100% against themselves (nothing in
    # normalise breaks a real label). Needs data/processed from prepare_data.py, so CI skips it.
    files = sorted((Path(__file__).resolve().parents[1] / "data" / "processed").glob("*.jsonl"))
    if not files:
        pytest.skip("data/processed not built (run scripts/prepare_data.py)")
    targets = [json.loads(line)["target"] for f in files for line in f.read_text().splitlines() if line.strip()]
    assert len(targets) == 973
    failures = [t for t in targets if not score_one(t, json.loads(t))["all_exact"]]
    assert failures == []
