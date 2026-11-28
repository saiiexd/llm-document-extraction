r"""Step 7: serve the extractor over HTTP with FastAPI.

Run (from the repo root; the package is installed into .venv in editable mode by uv):
  uv run uvicorn llm_document_extraction.serve:app --port 8000

Choose the model with environment variables (defaults = the fine-tuned model):
  MODEL_ID=Qwen/Qwen3-1.7B             base model on the Hugging Face Hub
  ADAPTER_PATH=models/qwen3-1.7b-qlora LoRA adapter folder; set it to "" to serve the base model only
  LOAD_4BIT=1                          1 = 4-bit (fits next to other GPU work), 0 = bf16
  e.g. ADAPTER_PATH= LOAD_4BIT=0 uv run uvicorn llm_document_extraction.serve:app --port 8000

Try it:
  curl -s localhost:8000/health
  curl -s localhost:8000/extract -H 'Content-Type: application/json' \
       -d '{"text": "BOOK TA .K (TAMAN DAYA) SDN BHD\nNO.53 55,57 & 59, JALAN SAGU 18\nTOTAL 9.00"}'
  Interactive docs: http://localhost:8000/docs

Note: 4-bit serving can score slightly differently from an evaluation run made in bf16, because
the weights are rounded differently. Report the setting you evaluated, not the one you served.
"""

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints

from llm_document_extraction.metrics import parse_output

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC / "index.html"       # the browser page served at /
DEMO_DATA = STATIC / "demo_data.json"    # saved test results the page shows; built by scripts/build_demo_data.py
MAX_CHARS = 20_000  # over 10x our longest receipt (check: max len of data/processed/*.jsonl text); blocks abuse, not real receipts

Extractor = Callable[[str], str]  # receipt text in, raw model output out (HFExtractor fits this)


class ExtractRequest(BaseModel):
    # strip + min_length=1 rejects "" and "   " with a 422 before the model is ever called
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CHARS)]


class Fields(BaseModel):
    company: str
    date: str
    address: str
    total: str


class ExtractResponse(BaseModel):
    fields: Fields | None  # None when the model did not return a valid JSON object with all 4 keys
    valid_json: bool
    raw: str               # the untouched model output, so a caller can see what went wrong
    latency_s: float
    model: str


def load_extractor_from_env() -> tuple[Extractor, str]:
    """Build the real model from env vars. Imported lazily so that importing this module
    (e.g. in tests) never pulls in torch or touches the GPU."""
    model_id = os.environ.get("MODEL_ID", "Qwen/Qwen3-1.7B")
    adapter = os.environ.get("ADAPTER_PATH", "models/qwen3-1.7b-qlora")
    load_4bit = os.environ.get("LOAD_4BIT", "1").lower() not in ("0", "false", "no", "")
    if adapter:
        path = Path(adapter) if Path(adapter).is_absolute() else ROOT / adapter
        # Without this check PEFT treats a missing folder as a Hub id and fails with a confusing error.
        if not (path / "adapter_config.json").exists():
            raise RuntimeError(f"no LoRA adapter at {path} (train it first, or set ADAPTER_PATH= for the base model)")
        adapter = str(path)
    name = f"{model_id} + {Path(adapter).name}" if adapter else model_id
    name += " (4-bit)" if load_4bit else " (bf16)"
    # Imported after the checks above, so a bad ADAPTER_PATH fails in a second, not after loading torch.
    from llm_document_extraction.inference import HFExtractor

    return HFExtractor(model_id, adapter=adapter or None, load_4bit=load_4bit), name


def create_app(extractor: Extractor | None = None, model_name: str = "stub") -> FastAPI:
    """Tests pass a fake extractor; the real server passes nothing and the model loads at startup."""
    state = {"extractor": extractor, "model": model_name}
    lock = threading.Lock()  # one GPU model: run requests one at a time instead of fighting for VRAM

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load once at startup, not per request: loading takes far longer than one extraction.
        if state["extractor"] is None:
            state["extractor"], state["model"] = load_extractor_from_env()
        yield

    app = FastAPI(title="Receipt field extraction", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        # One static page; its JavaScript calls POST /extract on this same server (so no CORS setup).
        return FileResponse(INDEX_HTML, media_type="text/html")

    @app.get("/demo_data.json", include_in_schema=False)
    def demo_data() -> FileResponse:
        # Read at request time (not import time) so tests can point DEMO_DATA at a small fixture.
        if not DEMO_DATA.exists():
            raise HTTPException(404, "demo_data.json not built: run scripts/build_demo_data.py")
        return FileResponse(DEMO_DATA, media_type="application/json")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": state["model"]}

    @app.post("/extract", response_model=ExtractResponse)
    def extract(req: ExtractRequest) -> ExtractResponse:
        # A plain `def` (not async) makes FastAPI run this in a worker thread, so slow
        # generation does not freeze the server for /health.
        with lock:
            start = time.perf_counter()
            raw = state["extractor"](req.text)
            latency = time.perf_counter() - start
        fields = parse_output(raw)  # same parser as evaluation, so "valid_json" means the same thing
        return ExtractResponse(fields=fields, valid_json=fields is not None, raw=raw,
                               latency_s=round(latency, 3), model=state["model"])

    return app


app = create_app()  # what uvicorn imports; the model loads when the server starts, not here
