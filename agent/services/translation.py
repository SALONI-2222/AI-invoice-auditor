"""Translation to English (used by the Lang-Bridge Tool).

The model comes from settings.translation_model (TRANSLATION_MODEL; the spec's model selection names
Cohere Command R+ on Bedrock). It defaults to LLM_MODEL (Nova Lite), and services/llm.py falls back to
LLM_MODEL automatically if the account has no access to the translation model.

1. Detect the source language locally with langdetect (no LLM call).
2. English text passes through unchanged with confidence 1.0.
3. Other languages are translated in chunks split on line boundaries. Each chunk is cached in
   Redis by prompt hash (services/llm.py), so the same content is never sent to the model twice.
4. The model returns {"translation": ..., "confidence": 0-1}. The invoice's confidence is the
   average over chunks, weighted by chunk length.
If the model call fails, the original text is kept and confidence is set to 0.0. That is below the
0.95 auto-approve threshold, so the invoice goes to manual review instead of being lost.
"""
from __future__ import annotations

import logging
from typing import Any

from config.rules import build_messages
from config.settings import get_settings
from services.language import detect_language
from services.llm import LLMError, complete_json

log = logging.getLogger(__name__)
MAX_OUTPUT_TOKENS = 4000  # Nova Lite allows 10,000; fits Ollama's num_ctx 8192 with one chunk


def _chunks(text: str, limit: int) -> list[str]:
    """Split on line boundaries so no invoice line is cut in half."""
    chunks, current = [], ""
    for line in text.splitlines(keepends=True):
        if current and len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
        current += line
    if current:
        chunks.append(current)
    return chunks


def _confidence(value: Any) -> float:
    """The model's self-reported confidence, clamped to 0-1. Unreadable means 0 (forces review)."""
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


def translate_text(text: str, source_language: str) -> tuple[str, float]:
    """Translate `text` to English with the configured model. Returns (english_text, confidence)."""
    settings = get_settings()
    parts, weighted, total_len = [], 0.0, 0
    for chunk in _chunks(text, settings.translation_chunk_chars):
        messages = build_messages("translate", persona="translator", source_language=source_language, text=chunk)
        try:
            result = complete_json(settings.translation_model, messages, max_tokens=MAX_OUTPUT_TOKENS)
        except LLMError as exc:
            if settings.translation_model == settings.llm_model:
                raise
            # e.g. the translation model answered, but not with the JSON the prompt asks for
            log.warning("%s: %s; retrying the chunk with %s", settings.translation_model, exc, settings.llm_model)
            result = complete_json(settings.llm_model, messages, max_tokens=MAX_OUTPUT_TOKENS)
        translation = str(result.get("translation") or "").strip()
        if not translation:
            raise LLMError(f"{settings.translation_model} returned an empty translation")
        parts.append(translation)
        weighted += _confidence(result.get("confidence")) * len(chunk)
        total_len += len(chunk)
    return "\n".join(parts), round(weighted / max(total_len, 1), 3)


def to_english(text: str, label: str = "") -> dict[str, Any]:
    """Detect, translate (or pass through) and never fail: returns language, text, confidence, warnings."""
    language, probability = detect_language(text)
    log.info("detected language %s (p=%.2f) for %s", language, probability, label)
    if language == "en":
        return {"source_language": "en", "probability": probability, "translated_text": text,
                "translation_confidence": 1.0, "warnings": []}
    model = get_settings().translation_model
    try:
        translated, confidence = translate_text(text, language)
        log.info("translated %s from %s with %s (confidence %.3f)", label, language, model, confidence)
        warnings: list[str] = []
    except LLMError as exc:
        log.warning("translation failed for %s: %s", label, exc)
        warnings = [f"Translation failed ({exc}); original {language} text used, confidence set to 0"]
        translated, confidence = text, 0.0
    return {"source_language": language, "probability": probability, "translated_text": translated,
            "translation_confidence": confidence, "warnings": warnings}
