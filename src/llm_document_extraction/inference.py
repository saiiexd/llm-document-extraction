"""Two ways to run a model on one receipt; both use the same prompt and greedy decoding.

- HFExtractor:     a Hugging Face model on our GPU (base Qwen3, or base + our LoRA adapter)
- OllamaExtractor: a model served by the local Ollama server (the larger qwen3:4b baseline)

Greedy decoding (always pick the most likely next token) makes results deterministic, so
differences between systems come from the models, not from random sampling.
"""

import http.client
import json
import time
import urllib.error
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llm_document_extraction.prompts import build_messages

MAX_NEW_TOKENS = 256  # the longest gold JSON is ~120 tokens; this leaves room without runaway output


class HFExtractor:
    def __init__(self, model_id: str, adapter: str | None = None, load_4bit: bool = False):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ) if load_4bit else None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, quantization_config=quant, device_map="cuda",
        )
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, receipt_text: str) -> str:
        prompt = self.tokenizer.apply_chat_template(
            build_messages(receipt_text), tokenize=False, add_generation_prompt=True,
            enable_thinking=False,  # Qwen3 can "think" before answering; we want the answer directly
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            temperature=None, top_p=None, top_k=None,  # silence sampling defaults; we decode greedily
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


class OllamaExtractor:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434/api/chat"):
        self.model, self.url = model, url

    def __call__(self, receipt_text: str) -> str:
        body = json.dumps({
            "model": self.model, "messages": build_messages(receipt_text), "stream": False,
            "options": {"temperature": 0, "num_predict": MAX_NEW_TOKENS, "seed": 42, "num_ctx": 4096},
        }).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        # Retry: on 2026-11-27 the Ollama server was killed by the out-of-memory killer mid-run and
        # restarted by systemd; without a retry one dropped request lost the whole run.
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    return json.loads(resp.read())["message"]["content"]
            except (urllib.error.URLError, ConnectionError, http.client.HTTPException):
                if attempt == 4:
                    raise
                time.sleep(15)
