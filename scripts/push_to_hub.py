"""Step 7: publish the LoRA adapter to the Hugging Face Hub.

Only the adapter is uploaded (tens of MB), not the 1.7B base model: anyone can load
Qwen/Qwen3-1.7B from the Hub and put our adapter on top with PEFT.

Before uploading:
  1. Log in once:  uv run hf auth login   (needs a token with write access)
  2. Replace models/qwen3-1.7b-qlora/README.md (PEFT writes a blank template card when it saves the
     adapter) with models/MODEL_CARD_TEMPLATE.md, filled in with real test results from results/.
     The script refuses to upload while template blanks remain.

Run:
  uv run python scripts/push_to_hub.py --repo-id <your-username>/qwen3-1.7b-sroie-qlora --dry-run
  uv run python scripts/push_to_hub.py --repo-id <your-username>/qwen3-1.7b-sroie-qlora
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("adapter_model.safetensors", "adapter_config.json")  # without these the adapter cannot be loaded


def files_to_upload(folder: Path) -> list[Path]:
    """Top-level files only: checkpoints/ holds intermediate training states we do not publish."""
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", required=True, help="e.g. your-username/qwen3-1.7b-sroie-qlora")
    ap.add_argument("--adapter-dir", default="models/qwen3-1.7b-qlora")
    ap.add_argument("--private", action="store_true", help="create the Hub repo as private")
    ap.add_argument("--dry-run", action="store_true", help="only list what would be uploaded; no network")
    args = ap.parse_args()

    folder = ROOT / args.adapter_dir
    files = files_to_upload(folder) if folder.is_dir() else []
    missing = [name for name in REQUIRED if not (folder / name).exists()]
    if missing:
        sys.exit(f"{folder} is missing {', '.join(missing)}. Has training finished?")
    card = folder / "README.md"
    if not card.exists():
        print("warning: no README.md model card; the Hub page will be empty")
    elif any(mark in card.read_text() for mark in ("[More Information Needed]", "{{")):
        # PEFT's auto card is mostly "[More Information Needed]"; our MODEL_CARD_TEMPLATE.md uses {{...}}.
        # Publishing either unfilled makes the project look unfinished.
        msg = f"{card} is still a template (blanks or {{{{PLACEHOLDERS}}}} left). Fill it in before uploading."
        if not args.dry_run:
            sys.exit(msg)
        print("warning: " + msg)

    print(f"{'Would upload' if args.dry_run else 'Uploading'} to {args.repo_id}"
          f" ({'private' if args.private else 'public'}):")
    for p in files:
        print(f"  {p.name:32s} {p.stat().st_size / 2**20:8.2f} MB")
    if args.dry_run:
        return

    from huggingface_hub import HfApi  # imported here so --dry-run works offline and without a token

    api = HfApi()
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=args.repo_id,
                      allow_patterns=[p.name for p in files], commit_message="Upload QLoRA adapter")
    print(f"done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
