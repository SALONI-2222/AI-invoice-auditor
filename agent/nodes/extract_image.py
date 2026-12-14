"""Extractor agent for scanned images (PNG/JPG/TIFF). Tool: Data Harvester Tool.

Tesseract OCR first (no LLM). If OCR finds almost no text, the multi-modal fallback lets a vision
model (VISION_MODEL, Nova Lite by default) transcribe the image; the method is then "vision-llm".
"""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from state import InvoiceState
from tools.invoice_tools import data_harvester


@guarded("extract_image")
def extract_image_node(state: InvoiceState) -> dict[str, Any]:
    harvested = data_harvester(state["file_path"], "image")
    text, method = harvested["text"], harvested["method"]
    if not text.strip():
        raise ValueError("OCR found no text in the image")
    audit_repo.save_extraction(state["invoice_id"], method, text)
    return {"raw_text": text, "extraction_method": method}
