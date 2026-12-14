"""translate node with Nova Lite replies faked (no AWS, no database, no Redis needed)."""
from types import SimpleNamespace

import litellm
import pytest

from database import audit_repo
from nodes import translate
from services import cache

SPANISH = ("Número de factura: INV-ES-002\nFecha: 20/09/2026\nProveedor: Transportes Iberia SA\n"
           "Gracias por su confianza. Pago a treinta días mediante transferencia bancaria.\n")
# Nova often wraps JSON in ``` fences and puts real newlines inside the string
NOVA_REPLY = ('```json\n{"translation": "Invoice Number: INV-ES-002\nDate: 20/09/2026\n'
              'Vendor: Transportes Iberia SA\nThank you for your trust. Payment in thirty days by bank transfer.",'
              ' "confidence": "0.96"}\n```')


class MemoryCache:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = value

    def ping(self):
        return True


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_completion(model, messages, **kwargs):
        seen.append({"model": model, "messages": messages, **kwargs})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=NOVA_REPLY))])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(audit_repo, "save_translation", lambda *args: None)
    cache.set_client(MemoryCache())
    yield seen
    cache.set_client(None)


def run(text):
    return translate.translate_node({"raw_text": text, "invoice_id": "test", "file_name": "t.docx", "warnings": []})


def test_spanish_is_translated_with_nova_lite(calls):
    out = run(SPANISH)
    assert out["source_language"] == "es"
    assert out["translated_text"].startswith("Invoice Number: INV-ES-002\nDate: 20/09/2026")
    assert out["translation_confidence"] == 0.96
    assert calls[0]["model"] == "bedrock/amazon.nova-lite-v1:0"
    assert calls[0]["messages"][0]["role"] == "system" and calls[0]["temperature"] == 0.0


def test_same_text_is_served_from_cache(calls):
    run(SPANISH)
    run(SPANISH)
    assert len(calls) == 1


def test_english_skips_the_llm(calls):
    out = run("Invoice Number: INV-EN-001\nThank you for your business, payment is due within thirty days.\n")
    assert (out["source_language"], out["translation_confidence"]) == ("en", 1.0)
    assert calls == []


def test_bedrock_failure_keeps_text_and_forces_review(monkeypatch, calls):
    def broken(*args, **kwargs):
        raise RuntimeError("AccessDeniedException: model access not enabled")

    monkeypatch.setattr(litellm, "completion", broken)
    out = run(SPANISH)
    assert out["translated_text"] == SPANISH and out["translation_confidence"] == 0.0
    assert "Translation failed" in out["warnings"][0]
