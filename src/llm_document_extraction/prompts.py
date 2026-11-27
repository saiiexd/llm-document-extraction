"""The single prompt every model gets: base models, the 4B baseline and the fine-tuned model.

Using one fixed prompt is what makes the comparison fair. The instructions describe the SROIE
labelling convention (e.g. total without currency, date without time), so zero-shot models are
told the same rules the fine-tuned model learns from examples.
"""

SYSTEM_PROMPT = """You extract key fields from the OCR text of a scanned receipt.

Return ONLY a JSON object with exactly these keys:
{"company": "...", "date": "...", "address": "...", "total": "..."}

Rules:
- company: the name of the business that issued the receipt, copied as printed.
- date: the receipt date as printed, without the time.
- address: the business address, all address lines joined with a single space, copied as printed.
- total: the final amount paid, as a number with two decimals and no currency (e.g. "9.00").
- If a field is not present, use "".
- No explanations, no markdown, only the JSON object."""


def build_messages(receipt_text: str) -> list[dict]:
    """Chat messages for one receipt (system rules + the receipt text)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Receipt OCR text:\n{receipt_text}"},
    ]
