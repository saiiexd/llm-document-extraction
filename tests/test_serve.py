"""API tests with a fake extractor: they check the HTTP contract without loading any model."""

import subprocess
import sys

from fastapi.testclient import TestClient

import pytest

from llm_document_extraction import serve
from llm_document_extraction.serve import MAX_CHARS, create_app

GOOD = '{"company": "BOOK TA .K", "date": "25/12/2018", "address": "JALAN SAGU 18", "total": "9.00"}'


def client(output: str = GOOD) -> TestClient:
    return TestClient(create_app(extractor=lambda text: output, model_name="stub"))


def test_importing_serve_does_not_import_torch():
    # Run in a fresh interpreter: another test may already have imported torch in this one.
    code = "import sys, llm_document_extraction.serve; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_health():
    assert client().get("/health").json() == {"status": "ok", "model": "stub"}


def test_index_page_is_served():
    resp = client().get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    # Relative URLs, so the same page also works from a static host under a sub-path.
    assert 'fetch("extract"' in resp.text and 'fetch("demo_data.json")' in resp.text


def test_demo_data_served_or_clear_404(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "DEMO_DATA", tmp_path / "missing.json")
    assert client().get("/demo_data.json").status_code == 404
    path = tmp_path / "demo_data.json"
    path.write_text('{"receipts": []}')
    monkeypatch.setattr(serve, "DEMO_DATA", path)
    resp = client().get("/demo_data.json")
    assert resp.status_code == 200 and resp.json() == {"receipts": []}


def test_lifespan_keeps_injected_extractor():
    # `with` runs startup; it must use the stub, not load the real model.
    with client() as c:
        assert c.get("/health").json()["model"] == "stub"


def test_extract_valid_output():
    body = client().post("/extract", json={"text": "BOOK TA .K\nTOTAL 9.00"}).json()
    assert body["valid_json"] is True
    assert body["fields"] == {"company": "BOOK TA .K", "date": "25/12/2018",
                              "address": "JALAN SAGU 18", "total": "9.00"}
    assert body["raw"] == GOOD and body["model"] == "stub" and body["latency_s"] >= 0


def test_extract_invalid_output_returns_null_fields():
    body = client("Sorry, I cannot read this receipt.").post("/extract", json={"text": "x"}).json()
    assert body["valid_json"] is False and body["fields"] is None
    assert body["raw"] == "Sorry, I cannot read this receipt."


def test_bad_input_is_rejected_with_422():
    c = client()
    assert c.post("/extract", json={"text": ""}).status_code == 422
    assert c.post("/extract", json={"text": "   \n"}).status_code == 422
    assert c.post("/extract", json={}).status_code == 422
    assert c.post("/extract", json={"text": "a" * (MAX_CHARS + 1)}).status_code == 422


def test_lifespan_loads_model_when_none_injected(monkeypatch):
    # The real server passes no extractor; startup must call the loader exactly once.
    calls = []
    def fake_loader():
        calls.append(1)
        return (lambda text: GOOD), "fake-model"
    monkeypatch.setattr(serve, "load_extractor_from_env", fake_loader)
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["model"] == "fake-model"
        assert c.post("/extract", json={"text": "x"}).json()["valid_json"] is True
    assert calls == [1]


def test_missing_adapter_fails_clearly(monkeypatch, tmp_path):
    # An empty folder (training not finished) must give our error, not a PEFT "Hub id" error.
    monkeypatch.setenv("ADAPTER_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="no LoRA adapter"):
        serve.load_extractor_from_env()
