"""Source-language detection (no LLM needed)."""
from __future__ import annotations

import re

from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0  # langdetect is random by default; make it deterministic

_LETTERS_ONLY = re.compile(r"[^\w\s]|\d|_")


def detect_language(text: str) -> tuple[str, float]:
    """Return (ISO-639-1 code, probability). Numbers and symbols are stripped first because
    invoices are mostly digits, which confuses the detector."""
    sample = _LETTERS_ONLY.sub(" ", text)
    sample = re.sub(r"\s+", " ", sample).strip()[:5000]
    if len(sample) < 20:
        return "en", 0.5
    try:
        best = detect_langs(sample)[0]
        return best.lang, float(best.prob)
    except LangDetectException:
        return "en", 0.5
