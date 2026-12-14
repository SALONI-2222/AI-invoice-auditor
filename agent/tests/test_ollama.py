"""LLM_PROVIDER=ollama: settings, the real LiteLLM -> Ollama HTTP calls, and the startup model check.

A tiny HTTP server in this process plays Ollama (/api/version, /api/tags, /api/chat, /api/embed), so these
tests check the exact requests LiteLLM sends without needing Ollama installed.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from config import settings as settings_module
from config.settings import Settings

BASE = {"postgres_user": "u", "postgres_password": "p"}


class FakeOllama(BaseHTTPRequestHandler):
    requests: list = []
    installed = ["qwen2.5:7b", "bge-m3:latest"]
    chat_reply = '{"translation": "Invoice Number: INV-1", "confidence": 0.96}'

    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, body: dict, status: int = 200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/version":
            self._send({"version": "0.12.0"})
        elif self.path == "/api/tags":
            self._send({"models": [{"name": n, "model": n} for n in FakeOllama.installed]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append((self.path, body))
        if self.path == "/api/chat":
            self._send({"model": body["model"], "created_at": "2026-10-15T00:00:00Z", "done": True,
                        "message": {"role": "assistant", "content": FakeOllama.chat_reply},
                        "prompt_eval_count": 10, "eval_count": 5})
        elif self.path == "/api/embed":
            self._send({"model": body["model"], "embeddings": [[0.1] * 1024 for _ in body["input"]],
                        "prompt_eval_count": 3})
        else:
            self._send({"error": "not found"}, 404)


@pytest.fixture
def ollama(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeOllama.requests = []
    FakeOllama.installed = ["qwen2.5:7b", "bge-m3:latest"]
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}/")
    settings_module.get_settings.cache_clear()
    from services import embeddings, llm  # no Redis in unit tests: caching off

    monkeypatch.setattr(llm, "cache_get", lambda key: None)
    monkeypatch.setattr(llm, "cache_set", lambda *a: None)
    monkeypatch.setattr(embeddings, "cache_get", lambda key: None)
    monkeypatch.setattr(embeddings, "cache_set", lambda *a: None)
    yield FakeOllama
    server.shutdown()
    settings_module.get_settings.cache_clear()


# ---------------------------------------------------------------- settings

def test_ollama_defaults():
    s = Settings(**BASE, llm_provider="ollama")
    assert s.llm_model == s.translation_model == s.reasoning_model == s.rag_model == "ollama_chat/qwen2.5:7b"
    assert (s.embedding_model, s.embedding_dim) == ("ollama/bge-m3", 1024)
    assert s.llm_timeout_seconds == 300
    assert s.ollama_base_url == "http://host.docker.internal:11434"


def test_provider_is_case_insensitive_and_bedrock_unchanged():
    assert Settings(**BASE, llm_provider="Ollama").llm_provider == "ollama"
    s = Settings(**BASE)
    assert (s.llm_model, s.embedding_model, s.llm_timeout_seconds) == (
        "bedrock/amazon.nova-lite-v1:0", "bedrock/amazon.titan-embed-text-v2:0", 90)


def test_ollama_model_names(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setenv("EMBEDDING_DIM", "768")
    s = Settings(**BASE, llm_provider="ollama")
    assert (s.rag_model, s.embedding_model, s.embedding_dim) == ("ollama_chat/qwen2.5:3b", "ollama/nomic-embed-text", 768)


def test_each_embedding_model_gets_its_own_collection():
    bedrock, local = Settings(**BASE), Settings(**BASE, llm_provider="ollama")
    assert bedrock.collection_name == "invoice_chunks__amazon.titan-embed-text-v2-0"
    assert local.collection_name == "invoice_chunks__bge-m3"


# ---------------------------------------------------------------- real LiteLLM -> Ollama HTTP

def test_json_call_uses_ollama_chat_with_json_mode_and_context_window(ollama):
    from services.llm import complete_json

    result = complete_json("ollama_chat/qwen2.5:7b", [{"role": "user", "content": "Translate: Rechnung"}],
                           max_tokens=4000)
    assert result == {"translation": "Invoice Number: INV-1", "confidence": 0.96}
    path, body = ollama.requests[-1]
    assert path == "/api/chat"
    assert body["model"] == "qwen2.5:7b"
    assert body["format"] == "json"
    assert body["options"]["num_ctx"] == 8192
    assert body["options"]["num_predict"] == 4000
    assert body["options"]["temperature"] == 0.0
    assert body["keep_alive"] == "30m"
    assert body["stream"] is False


def test_plain_call_has_no_json_mode_and_drops_think_block(ollama):
    from services.llm import complete

    ollama.chat_reply = "<think>let me check the totals</think>The invoice matches the PO."
    try:
        text = complete("ollama_chat/qwen2.5:7b", [{"role": "user", "content": "Summarise"}])
    finally:
        ollama.chat_reply = FakeOllama.chat_reply
    assert text == "The invoice matches the PO."
    assert "format" not in ollama.requests[-1][1]


def test_embeddings_go_to_ollama_embed(ollama):
    from services.embeddings import embed_texts

    vectors = embed_texts(["unit price above PO", "GST mismatch"])
    assert [len(v) for v in vectors] == [1024, 1024]
    assert [(p, b["model"], b["input"]) for p, b in ollama.requests] == [
        ("/api/embed", "bge-m3", ["unit price above PO"]),
        ("/api/embed", "bge-m3", ["GST mismatch"]),
    ]


def test_wrong_embedding_size_says_what_to_set(ollama, monkeypatch):
    from services.embeddings import embed_texts
    from services.llm import LLMError

    monkeypatch.setenv("EMBEDDING_DIM", "768")
    settings_module.get_settings.cache_clear()
    with pytest.raises(LLMError, match="EMBEDDING_DIM=1024"):
        embed_texts(["x"])


# ---------------------------------------------------------------- startup checks

def test_dependency_gate_includes_ollama_only_when_selected(ollama, monkeypatch):
    from services import dependencies

    assert "ollama" in dependencies.active_checks()
    assert dependencies.active_checks()["ollama"]() is True
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    settings_module.get_settings.cache_clear()
    assert "ollama" not in dependencies.active_checks()


def test_models_present(ollama):
    from services import ollama_check

    assert ollama_check.required_models() == ["bge-m3", "qwen2.5:7b"]
    assert ollama_check.missing_models() == []
    ollama_check.check_models_pulled()  # no error


def test_missing_model_gives_the_pull_command(ollama):
    from services import ollama_check

    ollama.installed = ["bge-m3:latest", "qwen2.5:3b"]  # wrong size pulled
    with pytest.raises(RuntimeError, match=r"ollama pull qwen2\.5:7b"):
        ollama_check.check_models_pulled()


def test_ollama_down_is_reported_with_a_hint(monkeypatch):
    from services import dependencies, ollama_check

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    settings_module.get_settings.cache_clear()
    try:
        assert ollama_check.ping() is False
        for name in ("postgres", "qdrant", "redis", "mock-erp"):
            monkeypatch.setitem(dependencies.CHECKS, name, lambda: True)
        with pytest.raises(RuntimeError, match="ollama.*Start the Ollama app"):
            dependencies.wait_for_dependencies(1)
    finally:
        settings_module.get_settings.cache_clear()


def test_switching_embedding_model_creates_a_fresh_collection(monkeypatch):
    from qdrant_client import QdrantClient

    from services import vector_store

    monkeypatch.setattr(vector_store, "_client", QdrantClient(location=":memory:"))
    settings_module.get_settings.cache_clear()
    try:
        assert vector_store.ensure_collection() is True       # first start on Bedrock: created
        assert vector_store.ensure_collection() is False      # restart: reused
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        settings_module.get_settings.cache_clear()
        assert vector_store.ensure_collection() is True       # switched to Ollama: its own new collection
        names = {c.name for c in vector_store.client().get_collections().collections}
        assert names == {"invoice_chunks__amazon.titan-embed-text-v2-0", "invoice_chunks__bge-m3"}
    finally:
        settings_module.get_settings.cache_clear()
