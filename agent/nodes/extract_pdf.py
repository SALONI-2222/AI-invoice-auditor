"""Extractor agent for PDFs (no LLM). Tool: Data Harvester Tool (text layer via pdfplumber, OCR for scans)."""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from state import InvoiceState
from tools.invoice_tools import data_harvester


@guarded("extract_pdf")
def extract_pdf_node(state: InvoiceState) -> dict[str, Any]:
    harvested = data_harvester(state["file_path"], "pdf")
    text, method = harvested["text"], harvested["method"]
    if not text.strip():
        raise ValueError("no text could be extracted from the PDF (even with OCR)")
    audit_repo.save_extraction(state["invoice_id"], method, text)  # raw text is stored before anything else
    return {"raw_text": text, "extraction_method": method}
