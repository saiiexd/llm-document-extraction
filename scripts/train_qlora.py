"""QLoRA fine-tuning of Qwen3 on the SROIE training split.

QLoRA = load the base model in 4-bit (frozen) + train small LoRA adapter matrices in bf16.
Only the adapters (~1% of parameters) get gradients, which is why a 1.7B model trains on 6 GB.

Run:
  uv run python scripts/train_qlora.py --model Qwen/Qwen3-1.7B --out models/qwen3-1.7b-qlora
  uv run python scripts/train_qlora.py ... --max-steps 10      # timing test only

Settings follow common QLoRA practice (QLoRA paper; Raschka's LoRA experiments): LoRA on all
linear layers, r=16, alpha=32, lr 2e-4, paged 8-bit AdamW. See DECISIONS.md.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainingArguments)

from llm_document_extraction.training_data import build_example, pad_batch

ROOT = Path(__file__).resolve().parents[1]
MAX_LEN = 1536  # longest train example is ~1,150 tokens; build_example raises if any exceed this


def load(split: str, tok) -> list[dict]:
    rows = [json.loads(l) for l in (ROOT / f"data/processed/{split}.jsonl").open()]
    return [build_example(tok, r["text"], r["target"], MAX_LEN) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1)  # batch 2 ran out of memory on 6 GB (logits: tokens x 152k vocab)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    train, val = load("train", tok), load("val", tok)
    print(f"train {len(train)}  val {len(val)}  longest {max(len(e['input_ids']) for e in train)} tokens")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",       # NF4: 4-bit format suited to normally distributed weights
            bnb_4bit_compute_dtype=torch.bfloat16,              # matmuls run in bf16 after de-quantising
            bnb_4bit_use_double_quant=True,                     # also compress the quantisation constants
        ),
    )
    # Freezes base weights, enables gradient checkpointing (recompute activations to save memory).
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    out = ROOT / args.out
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out / "checkpoints"),
            num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,    # effective batch = batch x grad_accum
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.05,
            optim="paged_adamw_8bit", bf16=True,
            logging_steps=5, eval_strategy="epoch" if args.max_steps < 0 else "no",
            save_strategy="epoch" if args.max_steps < 0 else "no", save_only_model=True, report_to="none", seed=args.seed,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        ),
        train_dataset=train, eval_dataset=val,
        data_collator=lambda batch: pad_batch(batch, tok.pad_token_id),
    )
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    minutes = round((time.time() - start) / 60, 1)

    if args.max_steps > 0:
        print(f"TIMING: {args.max_steps} steps in {minutes} min, peak VRAM {torch.cuda.max_memory_allocated() // 2**20} MB")
        return

    model.save_pretrained(out)  # saves only the adapter (a few tens of MB), not the base model
    tok.save_pretrained(out)
    log = {
        "base_model": args.model, "args": vars(args), "train_minutes": minutes,
        "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20,
        "history": trainer.state.log_history,
    }
    (out / "training_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: v for k, v in log.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
