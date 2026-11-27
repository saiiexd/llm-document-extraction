import pytest
from transformers import AutoTokenizer

from llm_document_extraction.training_data import IGNORE, build_example, inference_prompt, pad_batch

TARGET = '{"company": "SHOP", "date": "01/01/2018", "address": "1 ROAD", "total": "9.00"}'


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")  # cached after prepare_data.py


def test_prompt_part_is_identical_to_inference_input(tok):
    ex = build_example(tok, "SHOP\nTOTAL 9.00", TARGET, max_len=2048)
    prompt_ids = tok(inference_prompt(tok, "SHOP\nTOTAL 9.00"), add_special_tokens=False)["input_ids"]
    assert ex["input_ids"][: len(prompt_ids)] == prompt_ids


def test_loss_only_on_target_and_end_token(tok):
    ex = build_example(tok, "SHOP", TARGET, max_len=2048)
    trained = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != IGNORE]
    assert tok.decode(trained) == TARGET + tok.eos_token


def test_too_long_example_raises_instead_of_truncating(tok):
    with pytest.raises(ValueError):
        build_example(tok, "WORD " * 3000, TARGET, max_len=1024)


def test_pad_batch_masks_padding(tok):
    a = build_example(tok, "A", TARGET, 2048)
    b = build_example(tok, "A LONGER RECEIPT TEXT", TARGET, 2048)
    batch = pad_batch([a, b], tok.pad_token_id)
    short = 0 if len(a["input_ids"]) < len(b["input_ids"]) else 1
    assert batch["attention_mask"][short, -1] == 0 and batch["labels"][short, -1] == IGNORE
