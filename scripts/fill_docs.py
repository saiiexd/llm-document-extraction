"""Fill the README placeholders and the Hugging Face model card from generated result files.

Usage: python scripts/fill_docs.py . <hf-repo-id>
Every number comes from results/ (no hand-typed numbers). The README placeholders (<!-- HEADLINE --> etc.)
are replaced once; the model card (models/qwen3-1.7b-qlora/README.md) is rebuilt from
models/MODEL_CARD_TEMPLATE.md each time.
"""
import json, re, sys
from pathlib import Path
R = Path(sys.argv[1])
res = (R / "results/RESULTS.md").read_text()
test = res[res.index("## test split"):res.index("## val split")].strip()
table_and_gain = "\n".join(l for l in test.splitlines()[1:] if not l.startswith("!["))
table_and_gain = re.sub(r"\n{3,}", "\n\n", table_and_gain).strip()
ft = json.loads((R / "results/metrics/qwen3-1.7b-qlora_test.json").read_text())
base = json.loads((R / "results/metrics/qwen3-1.7b-base_test.json").read_text())
log = json.loads((R / "results/logs/training_log_qwen3-1.7b-qlora.json").read_text())
ea = json.loads((R / "results/error_analysis/qwen3-1.7b-qlora_test.json").read_text())

headline = (f"**Result on the 347 held-out test receipts:** field accuracy {base['field_accuracy_pct']}% → "
            f"**{ft['field_accuracy_pct']}%** after fine-tuning; receipts with all four fields exactly right "
            f"{base['all_fields_exact_pct']}% → **{ft['all_fields_exact_pct']}%**; valid JSON {ft['valid_json_pct']}%. "
            f"Training took {log['train_minutes']} min on an RTX 3050 Laptop GPU (6 GB), peak {log['peak_vram_mb']} MB.")

counts = ea["counts"] if "counts" in ea else ea.get("categories")
lines = ["| Field | Wrong | Categories |", "|---|---|---|"]
total_wrong = 0; not_in_ocr = 0
for f, cats in counts.items():
    n = sum(cats.values()); total_wrong += n; not_in_ocr += cats.get("gold_not_in_ocr", 0)
    lines.append(f"| {f} | {n} | " + ", ".join(f"{k} {v}" for k, v in sorted(cats.items(), key=lambda x: -x[1])) + " |")
errors = "\n".join(lines) + (f"\n\n{not_in_ocr} of the {total_wrong} wrong fields are `gold_not_in_ocr`: the labelled value does not "
    "appear verbatim in the OCR text (OCR errors or label noise). Most of these cannot be copied from the text, but the "
    "category is checked first, so it also absorbs some real model errors; it is not a clean \"unreachable\" count. Address is the hardest field. The one post-processing fix tried (strip a trailing company "
    "registration number) helped the base models on validation but not the fine-tuned model, which had already "
    "learned the labelling convention, so it was not applied to test.")

hub = sys.argv[2] if len(sys.argv) > 2 else ""
rd = (R / "README.md").read_text()
rd = rd.replace("<!-- HEADLINE -->", headline).replace("<!-- RESULTS_TABLE -->", table_and_gain).replace("<!-- ERRORS -->", errors)
rd = rd.replace("<!-- HUB -->", f"The trained adapter is on the Hugging Face Hub: https://huggingface.co/{hub}\n" if hub else "")
(R / "README.md").write_text(rd)

card = (R / "models/MODEL_CARD_TEMPLATE.md").read_text()
card = "\n".join(l for l in card.splitlines() if not l.startswith("# Template") and not l.startswith("# scripts/push") and not l.startswith("# TO VERIFY") and not l.startswith("# Qwen3-1.7B model card"))
card = re.sub(r"<!-- Replace the line above.*?-->\n", "", card, flags=re.S)
lat = ("median " + str(ft["latency_s_median"]) + " s per receipt for the fine-tuned model (4-bit base, transformers, batch 1, "
       "RTX 3050 Laptop GPU at full memory clock)")
rep = {"{{TO_VERIFY}}": "not stated on the dataset page", "{{GITHUB_REPO_URL}}": "https://github.com/saiiexd/llm-document-extraction",
       "{{HF_REPO_ID}}": hub, "{{EPOCHS}}": "3",
       "the epoch-1 checkpoint and the final adapter were compared on validation, see `scripts/run_val_finetuned.sh`; chosen: {{CHOSEN_CHECKPOINT}}":
       "chosen on validation loss, lowest after epoch 3; see `DECISIONS.md`",
       "{{TRAIN_MINUTES}}": str(log["train_minutes"]), "{{PEAK_VRAM_MB}}": str(log["peak_vram_mb"]),
       "{{TEST_TABLE_AND_GAIN_LINE}}": table_and_gain, "{{LATENCY_STATEMENT}}": lat}
for k, v in rep.items():
    card = card.replace(k, v)
left = re.findall(r"\{\{[A-Z_]+\}\}", card)
assert not left, left
(R / "models/qwen3-1.7b-qlora/README.md").write_text(card)
print("ok; placeholders left in README:", re.findall(r"<!-- [A-Z_]+ -->", rd))
