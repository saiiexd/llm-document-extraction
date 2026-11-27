"""make_report.py must turn metric files into honest tables: right split, right order, no stale or
throttled numbers. All inputs are fake JSON files in tmp_path; no model or GPU is touched."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_report.py"
spec = importlib.util.spec_from_file_location("make_report", SCRIPT)
make_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_report)


def fake(name, split, acc=50.0, n=63, clock="missing", latency=9.99, vram=1000, **overrides):
    """A metric dict shaped like evaluate.py output. clock="missing" mimics the old files."""
    m = {"name": name, "split": split, "n": n, "valid_json_pct": 100.0,
         "company_exact_pct": acc, "date_exact_pct": acc, "address_exact_pct": acc, "total_exact_pct": acc,
         "field_accuracy_pct": acc, "all_fields_exact_pct": acc / 2,
         "latency_s_median": latency, "peak_vram_mb": vram}
    if clock != "missing":
        m["gpu_mem_clock_mhz_min"] = clock
    m.update(overrides)
    return m


def write(metrics_dir, m, stem=None):
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{stem or m['name'] + '_' + m['split']}.json").write_text(json.dumps(m))


def section(text, split):
    """The Markdown between '## <split> split' and the next '## ' heading."""
    start = text.index(f"## {split} split")
    end = text.find("\n## ", start + 1)
    return text[start:] if end == -1 else text[start:end]


@pytest.fixture
def dirs(tmp_path):
    return tmp_path / "metrics", tmp_path / "results"


def test_does_not_import_torch():
    """The report must run while training holds the GPU; checked in a fresh interpreter."""
    code = (f"import importlib.util, sys; s = importlib.util.spec_from_file_location('m', {str(SCRIPT)!r}); "
            "s.loader.exec_module(importlib.util.module_from_spec(s)); print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(SCRIPT.parents[1] / "src")})
    assert out.stdout.strip() == "False", out.stderr


def test_no_files_gives_not_run_rows_test_first(dirs):
    metrics, results = dirs
    metrics.mkdir()
    text = make_report.build_report(metrics, results)
    assert text.index("## test split") < text.index("## val split")
    for system in make_report.SYSTEMS:
        assert f"| {system} | not run |" in section(text, "test")
    assert (results / "RESULTS.md").read_text() == text
    assert not (results / "charts" / "accuracy_vs_latency_test.png").exists()


def test_fixed_row_order_and_extra_system_last(dirs):
    metrics, results = dirs
    for name in ["zzz-extra", "qwen3-4b-ollama", "qwen3-0.6b-base"]:
        write(metrics, fake(name, "val"))
    val = section(make_report.build_report(metrics, results), "val")
    order = [val.index(f"| {s} |") for s in [*make_report.SYSTEMS, "zzz-extra"]]
    assert order == sorted(order)


def test_splits_are_never_mixed(dirs):
    metrics, results = dirs
    write(metrics, fake("qwen3-1.7b-base", "val", acc=31.4))
    write(metrics, fake("qwen3-1.7b-base", "test", acc=86.8))
    text = make_report.build_report(metrics, results)
    assert "31.4" in section(text, "val") and "31.4" not in section(text, "test")
    assert "86.8" in section(text, "test") and "86.8" not in section(text, "val")


@pytest.mark.parametrize("clock, shown", [("missing", "throttled"), (None, "throttled"),
                                          (810, "throttled"), (7001, "9.99")])
def test_latency_only_shown_at_full_memory_clock(clock, shown):
    row = make_report.table_row("x", fake("x", "val", clock=clock))
    assert row.split(" | ")[-2] == shown


def test_ollama_null_vram_is_na():
    row = make_report.table_row("qwen3-4b-ollama", fake("qwen3-4b-ollama", "val", vram=None))
    assert row.endswith("| n/a |") and "None" not in row


def test_smoke_test_file_does_not_replace_full_run(dirs):
    metrics, results = dirs
    write(metrics, fake("qwen3-1.7b-base", "val", acc=72.2))
    write(metrics, fake("qwen3-1.7b-base", "val", acc=10.0, n=5), stem="qwen3-1.7b-base_val_first5")
    text = make_report.build_report(metrics, results)
    assert "72.2" in section(text, "val") and "| 10.0 |" not in text
    assert "qwen3-1.7b-base_val_first5.json" in text


def test_fine_tuning_gain_is_computed_in_points():
    systems = {"qwen3-1.7b-base": fake("qwen3-1.7b-base", "test", acc=72.2),
               "qwen3-1.7b-qlora": fake("qwen3-1.7b-qlora", "test", acc=79.3)}
    line = make_report.gain_line(systems)
    assert "field accuracy +7.1 pp" in line and "all fields exact +3.5 pp" in line


def test_fine_tuning_gain_flags_4bit_vs_bf16_base():
    """The adapter is scored on the 4-bit base it was trained on; the base row is bf16, so say so."""
    systems = {"qwen3-1.7b-base": fake("qwen3-1.7b-base", "val", load_4bit=False),
               "qwen3-1.7b-qlora": fake("qwen3-1.7b-qlora", "val", load_4bit=True)}
    assert "4-bit base" in make_report.gain_line(systems)
    systems["qwen3-1.7b-base"]["load_4bit"] = True
    assert "Note" not in make_report.gain_line(systems)


def test_fine_tuning_gain_absent_without_both_systems():
    line = make_report.gain_line({"qwen3-1.7b-base": fake("qwen3-1.7b-base", "test")})
    assert "not available" in line and "pp" not in line


def test_charts_written_only_for_present_data(dirs):
    metrics, results = dirs
    write(metrics, fake("qwen3-1.7b-base", "test", clock=7001))
    write(metrics, fake("qwen3-4b-ollama", "test", clock=810))
    text = make_report.build_report(metrics, results)
    charts = results / "charts"
    assert (charts / "field_exact_test.png").exists()
    assert not (charts / "field_exact_val.png").exists()  # no val files
    assert (charts / "accuracy_vs_latency_test.png").exists()
    assert "accuracy_vs_latency_test.png" in text


def test_stale_scatter_removed_when_no_valid_latency(dirs):
    metrics, results = dirs
    (results / "charts").mkdir(parents=True)
    stale = results / "charts" / "accuracy_vs_latency_test.png"
    stale.write_bytes(b"old")
    write(metrics, fake("qwen3-1.7b-base", "test", clock=810))
    make_report.build_report(metrics, results)
    assert not stale.exists()


def test_n_label_shows_range_when_runs_differ():
    assert make_report.n_label({"a": fake("a", "val", n=63)}) == "n=63"
    assert make_report.n_label({"a": fake("a", "val", n=10), "b": fake("b", "val", n=63)}) == "n=10-63"
