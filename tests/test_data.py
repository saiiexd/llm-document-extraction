import json

from llm_document_extraction.data import FIELDS, label_in_text, make_record, parse_box_file, receipt_to_text


def test_parse_box_file_keeps_commas_inside_text():
    content = (
        "247,265,628,265,628,315,247,315,RESTORAN WAN SHENG\n"
        "153,361,713,361,713,411,153,411,NO.2, JALAN TEMENGGUNG 19/9,\n"
        "\n"
        "bad line without coordinates\n"
    )
    assert parse_box_file(content) == ["RESTORAN WAN SHENG", "NO.2, JALAN TEMENGGUNG 19/9,"]


def test_receipt_to_text_drops_blank_segments_and_keeps_order():
    assert receipt_to_text(["SHOP", "  ", "", " TOTAL 9.00 "]) == "SHOP\nTOTAL 9.00"


def test_target_has_all_fields_in_fixed_order_even_if_missing():
    rec = make_record("X1", ["a"], {"total": "9.00", "company": "ACME"})
    target = json.loads(rec["target"])
    assert list(target) == list(FIELDS)
    assert target["date"] == "" and target["total"] == "9.00"


def test_label_in_text_ignores_case_and_whitespace():
    assert label_in_text("Taman Daya", "NO.53\nTAMAN  DAYA\nJOHOR")
    assert not label_in_text("SDN BHD", "SDN BND")  # an OCR error: the label is not copyable
    assert not label_in_text("", "anything")
