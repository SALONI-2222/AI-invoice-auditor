"""Text embeddings through LiteLLM: Bedrock (Titan Text Embeddings V2) or Ollama (bge-m3) by default.

Each vector is cached in Redis under emb:{sha256(model + text)}, so re-asking a
question or re-indexing unchanged text does not call the model again. Redis is
only a cache: if it is down, embeddings are simply computed again.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import litellm

from config.settings import get_settings
from services.cache import cache_get, cache_set
from services.llm import LLMError


def _vector(item: Any) -> list[float]:
    if isinstance(item, dict):
        return list(item["embedding"])
    return list(item.embedding)


def _key(model: str, text: str) -> str:
    return "emb:" + hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """One call per text: Titan embeddings accept a single input per request (and cache hits skip the call)."""
    settings = get_settings()
    extra = {}
    if settings.embedding_model.startswith("ollama/"):
        extra = {"api_base": settings.ollama_base_url, "keep_alive": settings.ollama_keep_alive}
    vectors = []
    for text in texts:
        key = _key(settings.embedding_model, text)
        cached = cache_get(key)
        if cached is not None:
            vectors.append(json.loads(cached))
            continue
        try:
            response = litellm.embedding(model=settings.embedding_model, input=[text],
                                         timeout=settings.llm_timeout_seconds, **extra)
        except Exception as exc:
            raise LLMError(f"embedding failed: {exc}") from exc
        vector = _vector(response.data[0])
        if len(vector) != settings.embedding_dim:
            raise LLMError(
                f"{settings.embedding_model} returns {len(vector)} numbers but EMBEDDING_DIM is "
                f"{settings.embedding_dim}; set EMBEDDING_DIM={len(vector)} in .env"
            )
        cache_set(key, json.dumps(vector), settings.embedding_cache_ttl_seconds)
        vectors.append(vector)
    return vectors
