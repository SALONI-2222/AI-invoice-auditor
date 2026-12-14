"""Checks for a local Ollama server (only used when LLM_PROVIDER=ollama).

Ollama runs on the host (on a Mac: the Ollama app, which uses the Apple GPU), not in a
container. The agent reaches it at OLLAMA_BASE_URL, http://host.docker.internal:11434 by default.
"""
from __future__ import annotations

import logging

import httpx

from config.settings import get_settings, ollama_name

log = logging.getLogger(__name__)


def ping() -> bool:
    try:
        return httpx.get(f"{get_settings().ollama_base_url}/api/version", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def required_models() -> list[str]:
    s = get_settings()
    models = [s.llm_model, s.reasoning_model, s.translation_model, s.rag_model, s.embedding_model]
    return sorted({ollama_name(m) for m in models if m.startswith(("ollama/", "ollama_chat/"))})


def _same(wanted: str, installed: str) -> bool:
    """'bge-m3' matches 'bge-m3:latest'; 'qwen2.5:7b' must match exactly."""
    if ":" not in wanted:
        wanted += ":latest"
    return installed == wanted


def missing_models() -> list[str]:
    response = httpx.get(f"{get_settings().ollama_base_url}/api/tags", timeout=5)
    response.raise_for_status()
    installed = [m.get("name") or m.get("model") or "" for m in response.json().get("models", [])]
    return [w for w in required_models() if not any(_same(w, i) for i in installed)]


def check_models_pulled() -> None:
    """Fail at startup with the exact command to run, instead of failing on the first invoice."""
    missing = missing_models()
    if missing:
        commands = " && ".join(f"ollama pull {m}" for m in missing)
        raise RuntimeError(f"Ollama is running but these models are not downloaded: {', '.join(missing)}. "
                           f"On your Mac run:  {commands}  then start the agent again: docker compose up -d")
    log.info("Ollama models ready: %s", ", ".join(required_models()))
