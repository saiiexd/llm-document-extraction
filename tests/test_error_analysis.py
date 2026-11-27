"""Tests for scripts/error_analysis.py on tiny handmade receipts. No model, no real result files."""

import importlib.util
import json
from pathlib import Path

# scripts/ is not a package, so load the script by its file path
_spec = importlib.util.spec_from_file_location(
    "error_analysis", Path(__file__).resolve().parents[1] / "scripts/error_analysis.py")
ea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ea)

OCR = """99 SPEED MART S/B (519537-X)
LOT P.T. 2811, JALAN ANGSA,
TAMAN BERKELEY
41150 KLANG, SELANGOR
21-05-17 04:56PM
TOTAL SALES (INCLUSIVE GST) RM
CASH RM
CHANGE RM
20.80
21.00
.20"""
GOLD = {"company": "99 SPEED MART S/B", "date": "21-05-17",
        "address": "LOT P.T. 2811, JALAN ANGSA, TAMAN BERKELEY 41150 KLANG, SELANGOR", "total": "20.80"}


def cat(field, pred, gold=None, text=OCR):
    return ea.categorise(field, pred, GOLD[field] if gold is None else gold, text)


def test_numbers_in_text_normalises_like_totals():
    assert ea.numbers_in_text("RM20.80\nCHANGE .20\n1,234.5") >= {"20.80", "0.20", "1234.50"}


def test_shared_categories_come_first():
    assert cat("company", None) == "invalid_json"
    assert cat("address", "  ") == "empty_prediction"
    # gold value that the receipt does not contain (label noise / OCR error)
    assert cat("address", "SHAH ALAM", gold="SNAH ALAM") == "gold_not_in_ocr"
    assert cat("total", "20.80", gold="33.90") == "gold_not_in_ocr"


def test_total_categories():
    assert cat("total", "21.00") == "wrong_amount_picked"  # the cash amount, printed on the receipt
    assert cat("total", "99.99") == "amount_not_in_ocr"
    # "5" only appears inside the date 21-05-17, which is not an amount
    assert cat("total", "5.00") == "amount_not_in_ocr"
    assert cat("total", "twenty") == "format"


def test_date_categories():
    assert cat("date", "21-05-17 04:56PM") == "extra_text"
    assert cat("date", "21/05/2017") == "format_mismatch"
    assert cat("date", "22-05-17") == "wrong_date"


def test_parse_date_reads_common_formats():
    assert ea.parse_date("06/11/2017") == ea.parse_date("6-11-17") == (6, 11, 17)
    assert ea.parse_date("2018-06-15") == ea.parse_date("15 JUN 2018") == (15, 6, 18)
    assert ea.parse_date("40170 SETIA ALAM") is None


def test_text_field_categories():
    assert cat("company", "99 SPEED MART S/B (519537-X)") == "extra_text"
    assert cat("company", "SPEED MART") == "truncated"
    assert cat("address", GOLD["address"] + ".") == "punctuation_only"
    assert cat("address", "LOT P.T. 2811, JALAN ANGSA, TAMAN BERKELY 41150 KLANG, SELANGOR") == "partial_overlap"
    assert cat("address", "NO 1 JALAN LAIN") == "other"


def test_analyse_counts_only_fields_marked_wrong():
    raw = json.dumps({**GOLD, "company": "SPEED MART", "total": "21.00"})
    row = {"id": "r1", "raw": raw, "gold": json.dumps(GOLD),
           "company_exact": False, "date_exact": True, "address_exact": True, "total_exact": False}
    out = ea.analyse([row], {"r1": OCR})
    assert out["n_wrong"] == {"company": 1, "date": 0, "address": 0, "total": 1}
    assert out["counts"]["company"] == {"truncated": 1}
    assert out["counts"]["total"] == {"wrong_amount_picked": 1}
    assert out["upper_bound_pct"] == {"company": 100.0, "date": 100.0, "address": 100.0, "total": 100.0}


def test_strip_registration_number_shapes():
    assert ea.strip_registration_number("99 SPEED MART S/B (519537-X)") == "99 SPEED MART S/B"
    assert ea.strip_registration_number("GARDENIA BAKERIES (KL) SDN BHD (139386 X)") == "GARDENIA BAKERIES (KL) SDN BHD"
    assert ea.strip_registration_number("BROADVIEW MARKETING SDN BHD(728384-M)") == "BROADVIEW MARKETING SDN BHD"
    # names that only look similar are left alone
    assert ea.strip_registration_number("GARDENIA BAKERIES (KL) SDN BHD") == "GARDENIA BAKERIES (KL) SDN BHD"
    assert ea.strip_registration_number("BHPETROL PERMAS JAYA 2") == "BHPETROL PERMAS JAYA 2"


def test_apply_fix_changes_only_company_and_keeps_invalid_json():
    raw = json.dumps({**GOLD, "company": "99 SPEED MART S/B (519537-X)", "address": "X (123456-A)"})
    fixed = json.loads(ea.apply_fix(raw))
    assert fixed["company"] == "99 SPEED MART S/B" and fixed["address"] == "X (123456-A)"
    assert ea.apply_fix("not json") == "not json"


def test_fix_report_counts_fixed_and_broken():
    good = {"id": "a", "raw": json.dumps(GOLD), "gold": json.dumps(GOLD)}
    bad = {"id": "b", "raw": json.dumps({**GOLD, "company": GOLD["company"] + " (519537-X)"}), "gold": json.dumps(GOLD)}
    report = ea.fix_report([good, bad])
    assert report["fields"]["company"] == {"before_exact_pct": 50.0, "after_exact_pct": 100.0, "fixed": 1, "broken": 0}
    assert report["fields"]["total"]["fixed"] == report["fields"]["total"]["broken"] == 0
    assert report["helps"] is True


def _write_project(root: Path, name: str, split: str, company_pred: str) -> None:
    """A one-receipt fake project folder: data split + predictions file."""
    (root / "data/processed").mkdir(parents=True, exist_ok=True)
    (root / "results/predictions").mkdir(parents=True, exist_ok=True)
    (root / f"data/processed/{split}.jsonl").write_text(
        json.dumps({"id": "r1", "text": OCR, "target": json.dumps(GOLD)}) + "\n")
    raw = json.dumps({**GOLD, "company": company_pred})
    row = {"id": "r1", "raw": raw, "gold": json.dumps(GOLD), **ea.score_one(raw, GOLD)}
    (root / f"results/predictions/{name}_{split}.jsonl").write_text(json.dumps(row) + "\n")


def test_missing_predictions_file_is_not_run(tmp_path, capsys):
    assert ea.run_one("nope", "test", root=tmp_path) is None
    assert "not run" in capsys.readouterr().out


def test_run_one_writes_outputs(tmp_path):
    _write_project(tmp_path, "m", "val", "SPEED MART")
    ea.run_one("m", "val", root=tmp_path, fix=True)
    out = tmp_path / "results/error_analysis"
    assert json.loads((out / "m_val.json").read_text())["counts"]["company"] == {"truncated": 1}
    assert "| truncated |" in (out / "m_val.md").read_text()
    assert json.loads((out / "m_val_fix.json").read_text())["helps"] is False


def test_fix_is_not_applied_to_test_without_a_helpful_val_report(tmp_path, capsys):
    _write_project(tmp_path, "m", "test", "99 SPEED MART S/B (519537-X)")
    ea.run_one("m", "test", root=tmp_path, fix=True)
    assert not (tmp_path / "results/error_analysis/m_test_fix.json").exists()
    assert "NOT applied to test" in capsys.readouterr().out


def test_fix_reaches_test_only_if_it_helped_on_val(tmp_path, capsys):
    # val where the fix does nothing (truncated company) -> helps is False -> test stays untouched
    _write_project(tmp_path, "m", "val", "SPEED MART")
    _write_project(tmp_path, "m", "test", "99 SPEED MART S/B (519537-X)")
    ea.run_one("m", "val", root=tmp_path, fix=True)
    ea.run_one("m", "test", root=tmp_path, fix=True)
    assert not (tmp_path / "results/error_analysis/m_test_fix.json").exists()
    assert "NOT applied to test" in capsys.readouterr().out
    # val where the fix helps -> test now gets its own before/after report
    _write_project(tmp_path, "m", "val", "99 SPEED MART S/B (519537-X)")
    ea.run_one("m", "val", root=tmp_path, fix=True)
    ea.run_one("m", "test", root=tmp_path, fix=True)
    report = json.loads((tmp_path / "results/error_analysis/m_test_fix.json").read_text())
    assert report["fields"]["company"]["after_exact_pct"] == 100.0


def test_cell_keeps_a_markdown_row_on_one_line():
    assert ea.cell("NO 1,\nJALAN | X") == "NO 1, JALAN \\| X"
    assert ea.cell(None) == "(invalid JSON)" and ea.cell("") == '""'


def test_all_prediction_files_skips_smoke_tests(tmp_path):
    d = tmp_path / "results/predictions"
    d.mkdir(parents=True)
    for stem in ("a_test", "a_val", "b_val_first10"):
        (d / f"{stem}.jsonl").write_text("")
    assert ea.all_prediction_files(tmp_path) == [("a", "val"), ("a", "test")]
