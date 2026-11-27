"""Build results/RESULTS.md and the charts in results/charts/ from results/metrics/*.json.

Run:  uv run python scripts/make_report.py

Every number in the report is read from a metric file, never typed by hand, so the report cannot
drift from what evaluate.py actually measured. Re-run it after every new evaluation.

Rules this script enforces (see DECISIONS.md):
  - one table per split (test first, then val); val and test numbers are never mixed
  - latency is shown only if the GPU memory clock stayed at full speed during the run
  - smoke-test files (evaluate.py --limit, named *_firstN.json) are left out of the tables
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window, works without a display
import matplotlib.pyplot as plt

from llm_document_extraction.data import FIELDS

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("test", "val")  # test first: it is the headline result
SYSTEMS = ("qwen3-0.6b-base", "qwen3-1.7b-base", "qwen3-1.7b-qlora", "qwen3-4b-ollama")
BASE, TUNED = "qwen3-1.7b-base", "qwen3-1.7b-qlora"
# Full memory clock on this RTX 3050 is 7001 MHz. Runs that dipped below this were throttled
# (the GPU was stuck at 810 MHz on 2026-11-26), so their latency says nothing about the model.
FULL_CLOCK_MHZ = 7000

COLUMNS = [  # (header, metric key)
    ("Field acc %", "field_accuracy_pct"),
    ("All fields exact %", "all_fields_exact_pct"),
    ("Valid JSON %", "valid_json_pct"),
    *[(f"{f.capitalize()} exact %", f"{f}_exact_pct") for f in FIELDS],
]
GREYS = ["#222222", "#555555", "#888888", "#bbbbbb", "#dddddd"]
HATCHES = ["", "//", "..", "xx", "\\\\", "--"]  # one more than GREYS, so (grey, hatch) pairs repeat only after 30 systems


def load_metrics(metrics_dir: Path) -> tuple[dict, list[str]]:
    """Return ({split: {system: metrics}}, skipped file names).

    Keyed on the file name, not only on the JSON "name": a --limit smoke run writes
    <name>_<split>_first5.json with the same "name" inside, and must not replace the full run.
    """
    by_split, skipped = {}, []
    for path in sorted(metrics_dir.glob("*.json")):
        m = json.loads(path.read_text())
        if path.stem != f"{m.get('name')}_{m.get('split')}":
            skipped.append(path.name)
            continue
        by_split.setdefault(m["split"], {})[m["name"]] = m
    return by_split, skipped


def is_ollama(m: dict) -> bool:
    return "ollama" in m["name"]


def valid_latency(m: dict) -> float | None:
    """Median latency, or None if the run was throttled or did not record the clock."""
    clock = m.get("gpu_mem_clock_mhz_min")  # missing in old files, null if nvidia-smi failed
    if clock is None or clock < FULL_CLOCK_MHZ:
        return None
    return m.get("latency_s_median")


def fmt(value) -> str:
    return "n/a" if value is None else str(value)


def table_row(system: str, m: dict | None) -> str:
    if m is None:
        return f"| {system} | " + " | ".join(["not run"] * (len(COLUMNS) + 2)) + " |"
    lat = valid_latency(m)
    cells = [fmt(m.get(key)) for _, key in COLUMNS]
    cells.append("throttled" if lat is None else fmt(lat))
    cells.append(fmt(m.get("peak_vram_mb")))
    return f"| {system} | " + " | ".join(cells) + " |"


def ordered_systems(systems: dict) -> list[str]:
    """Fixed order first so tables are easy to compare, then any extra systems."""
    return list(SYSTEMS) + sorted(s for s in systems if s not in SYSTEMS)


def n_label(systems: dict) -> str:
    """'n=63', or 'n=10-63' if files in one split were run on different numbers of receipts."""
    ns = sorted({m["n"] for m in systems.values()})
    if not ns:
        return "no runs yet"
    return f"n={ns[0]}" if len(ns) == 1 else f"n={ns[0]}-{ns[-1]}"


def split_table(split: str, systems: dict) -> str:
    headers = ["System", *[h for h, _ in COLUMNS], "Median latency s", "Peak VRAM MB"]
    lines = [f"## {split} split ({n_label(systems)})", "",
             "| " + " | ".join(headers) + " |",
             "|" + "---|" * len(headers)]
    lines += [table_row(s, systems.get(s)) for s in ordered_systems(systems)]
    return "\n".join(lines)


def gain_line(systems: dict) -> str:
    """Fine-tuned minus base, in percentage points (pp), for the same model size and split."""
    if BASE not in systems or TUNED not in systems:
        return f"Fine-tuning gain: not available yet (needs both {BASE} and {TUNED} on this split)."
    b, t = systems[BASE], systems[TUNED]
    parts = [f"{label} {t[key] - b[key]:+.1f} pp" for label, key in
             [("field accuracy", "field_accuracy_pct"), ("all fields exact", "all_fields_exact_pct")]]
    line = f"Fine-tuning gain ({TUNED} minus {BASE}): " + ", ".join(parts) + "."
    if b.get("load_4bit") != t.get("load_4bit"):
        # QLoRA adapters are evaluated on the 4-bit base they were trained on, the base row may be bf16,
        # so the gain mixes the effect of fine-tuning with the effect of 4-bit loading.
        def precision(m): return "4-bit" if m.get("load_4bit") else "bf16"
        line += (f" Note: {TUNED} ran on a {precision(t)} base and {BASE} in {precision(b)}, "
                 "so this gain also includes the effect of 4-bit loading.")
    return line


def field_chart(split: str, systems: dict, out: Path) -> None:
    """Grouped bars: one group per field, one bar per system. Grey fills + hatches so it reads in print."""
    order = ordered_systems(systems)
    names = [s for s in order if s in systems]
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(names):
        style = order.index(name)  # fixed per system, so a system looks the same in every chart
        xs = [j + (i - (len(names) - 1) / 2) * width for j in range(len(FIELDS))]
        ys = [systems[name][f"{f}_exact_pct"] for f in FIELDS]
        bars = ax.bar(xs, ys, width * 0.92, label=name, color=GREYS[style % len(GREYS)],
                      hatch=HATCHES[style % len(HATCHES)], edgecolor="black", linewidth=0.6)
        ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=2)
    ax.set_xticks(range(len(FIELDS)), FIELDS)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Field")
    ax.set_ylabel("Exact match (%)")
    ax.set_title(f"Per-field exact match, {split} split ({n_label(systems)})")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(names))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def latency_scatter(split: str, systems: dict, out: Path) -> bool:
    """Field accuracy vs median latency, only for runs with a valid (unthrottled) latency.

    Returns False and removes any old chart if there is nothing valid to plot, so a stale
    picture from an earlier run is never left next to the new table.
    """
    points = [(name, valid_latency(m), m["field_accuracy_pct"], is_ollama(m))
              for name, m in systems.items() if valid_latency(m) is not None]
    if not points:
        out.unlink(missing_ok=True)
        return False
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, lat, acc, ollama in points:
        # different marker for Ollama: its latency comes from a different runtime (not like-for-like)
        ax.scatter(lat, acc, s=60, marker="s" if ollama else "o",
                   facecolor="white" if ollama else "#333333", edgecolor="black", zorder=3)
        ax.annotate(name, (lat, acc), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Median latency per receipt (s)")
    ax.set_ylabel("Field accuracy (%)")
    ax.set_title(f"Accuracy vs latency, {split} split ({n_label(systems)})")
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.25, y=0.15)
    if any(p[3] for p in points):
        fig.text(0.01, 0.01, "open square = Ollama (4-bit GGUF, llama.cpp): latency not like-for-like "
                 "with transformers", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def build_report(metrics_dir: Path, results_dir: Path) -> str:
    """Write RESULTS.md and charts into results_dir; return the Markdown text."""
    by_split, skipped = load_metrics(metrics_dir)
    charts = results_dir / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    md = ["# Results", "",
          "Generated by `scripts/make_report.py` from `results/metrics/*.json`. Do not edit by hand.", "",
          f"- Latency is shown only for runs whose GPU memory clock stayed at or above {FULL_CLOCK_MHZ} MHz; "
          "\"throttled\" means the run was slowed by the GPU power-cap problem (or did not record the clock), "
          "so its latency is not reported.",
          "- Ollama (4-bit GGUF, llama.cpp) and transformers latencies are not like-for-like: "
          "different runtime and precision, so compare latency only within one runtime. "
          "The qwen3:4b test latency was also measured while the machine was swapping heavily (see DECISIONS.md), "
          "so it overstates what the 4B model needs on an idle machine.",
          "- Peak VRAM n/a for Ollama: it runs in a separate server process that PyTorch cannot measure.", ""]
    if skipped:
        md += ["- Left out (smoke-test or renamed files): " + ", ".join(f"`{s}`" for s in skipped), ""]
    for split in SPLITS:
        systems = by_split.get(split, {})
        md += [split_table(split, systems), "", gain_line(systems), ""]
        if systems:
            field_chart(split, systems, charts / f"field_exact_{split}.png")
            md += [f"![Per-field exact match, {split}](charts/field_exact_{split}.png)", ""]
        else:
            (charts / f"field_exact_{split}.png").unlink(missing_ok=True)  # never leave a stale chart
        if split == "test":
            if latency_scatter(split, systems, charts / "accuracy_vs_latency_test.png"):
                md += ["![Accuracy vs latency, test](charts/accuracy_vs_latency_test.png)", ""]
            else:
                md += ["Accuracy-vs-latency chart: not drawn yet (no test run with a valid latency).", ""]
    text = "\n".join(md)
    (results_dir / "RESULTS.md").write_text(text)
    return text


def main() -> None:
    print(build_report(ROOT / "results/metrics", ROOT / "results"))


if __name__ == "__main__":
    main()
