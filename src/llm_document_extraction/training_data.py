"""Turn one (receipt text, target JSON) pair into token ids + labels for supervised fine-tuning.

Two rules matter:
1. The prompt part must be token-for-token identical to what HFExtractor sends at inference.
   We build it with the same chat template call, then append the target and the end token.
   (Tokenising prompt and target separately avoids tokens merging across the boundary.)
2. Loss is computed only on the target tokens. Prompt tokens get label -100, which PyTorch's
   cross-entropy ignores. The model learns to WRITE the answer, not to repeat the receipt.
"""

from llm_document_extraction.prompts import build_messages

IGNORE = -100


def inference_prompt(tokenizer, receipt_text: str) -> str:
    """Exactly the string HFExtractor feeds the model."""
    return tokenizer.apply_chat_template(
        build_messages(receipt_text), tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def build_example(tokenizer, receipt_text: str, target: str, max_len: int) -> dict:
    prompt_ids = tokenizer(inference_prompt(tokenizer, receipt_text), add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_len:
        # Never silently cut the answer off: a truncated target teaches the model broken JSON.
        raise ValueError(f"example has {len(input_ids)} tokens > max_len {max_len}")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE] * len(prompt_ids) + target_ids,
    }


def pad_batch(examples: list[dict], pad_id: int) -> dict:
    """Right-pad a batch to its longest example. Padding is masked out and ignored by the loss."""
    import torch

    width = max(len(e["input_ids"]) for e in examples)
    def pad(seq, value):
        return seq + [value] * (width - len(seq))
    return {
        "input_ids": torch.tensor([pad(e["input_ids"], pad_id) for e in examples]),
        "attention_mask": torch.tensor([pad(e["attention_mask"], 0) for e in examples]),
        "labels": torch.tensor([pad(e["labels"], IGNORE) for e in examples]),
    }
