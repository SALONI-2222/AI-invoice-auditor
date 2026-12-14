"""Multi-modal fallback for scans: a vision-capable model reads the image when OCR cannot.

Tesseract is the primary reader (fast, free, deterministic). When it returns almost nothing
(a photo, a skewed or low-contrast scan), the image is sent to VISION_MODEL (defaults to
LLM_MODEL; Amazon Nova Lite accepts images) with a transcription-only prompt. The model is told
to copy text exactly and never to interpret or summarise, so the rest of the pipeline treats the
result like OCR output. Any failure returns "" and the extractor reports "no text", as before.
"""
from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

from PIL import Image

from config.rules import build_messages
from config.settings import get_settings
from services.llm import LLMError, complete

log = logging.getLogger(__name__)
MAX_SIDE = 2000  # pixels; keeps the request small


def _data_url(path: str) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def transcribe_image(path: str) -> str:
    settings = get_settings()
    if not settings.vision_fallback_enabled:
        return ""
    try:
        messages = build_messages("vision_transcribe")
        messages[-1]["content"] = [
            {"type": "text", "text": messages[-1]["content"]},
            {"type": "image_url", "image_url": {"url": _data_url(path)}},
        ]
        text = complete(settings.vision_model, messages, max_tokens=3000, use_cache=False)
        log.info("vision model transcribed %s (%d characters)", Path(path).name, len(text))
        return text.strip()
    except (LLMError, OSError, KeyError) as exc:
        log.warning("vision fallback failed for %s: %s", Path(path).name, exc)
        return ""
