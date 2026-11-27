"""Turn SROIE receipts into (input text, target JSON) pairs for an LLM.

SROIE gives each receipt as:
  - words:    OCR text segments, roughly in reading order (one per detected line/box)
  - bboxes:   the position of each segment on the image
  - entities: the 4 labelled fields we want to extract

We use only the text. Bounding boxes would need a layout-aware model (e.g. LayoutLM);
a plain text LLM cannot use them. That is a deliberate scope choice (see DECISIONS.md).
"""

import json

FIELDS = ("company", "date", "address", "total")


def parse_box_file(content: str) -> list[str]:
    """Read an original SROIE OCR file. Each line is: x1,y1,x2,y2,x3,y3,x4,y4,TEXT

    TEXT itself can contain commas ("NO.2, JALAN TEMENGGUNG 19/9,"), so we split on the
    first 8 commas only. Splitting on every comma silently truncates lines; one public
    Hugging Face copy of SROIE has exactly that bug, which is why we read these files.
    """
    segments = []
    for line in content.splitlines():
        parts = line.split(",", 8)
        if len(parts) == 9:
            segments.append(parts[8])
    return segments


def receipt_to_text(words: list[str]) -> str:
    """Join OCR segments with newlines so the model sees the receipt's line structure."""
    return "\n".join(w.strip() for w in words if w and w.strip())


def target_json(entities: dict) -> str:
    """The exact string the model must learn to produce: one JSON object, fields in fixed order."""
    return json.dumps({f: (entities.get(f) or "") for f in FIELDS}, ensure_ascii=False)


def make_record(key: str, words: list[str], entities: dict) -> dict:
    """One training/evaluation example."""
    return {
        "id": key,
        "text": receipt_to_text(words),
        "target": target_json(entities),
    }


def label_in_text(label: str, text: str) -> bool:
    """Is the gold value present verbatim in the OCR text (ignoring case and spaces)?

    If not, the model cannot copy it and must "repair" OCR errors or join lines,
    which makes the field harder. We use this to measure how noisy the data is.
    """
    if not label:
        return False
    squash = lambda s: "".join(s.lower().split())
    return squash(label) in squash(text)
