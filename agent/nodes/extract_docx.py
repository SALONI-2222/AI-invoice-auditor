"""Extractor agent for Word documents (no LLM). Tool: Data Harvester Tool (paragraphs and tables)."""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from state import InvoiceState
from tools.invoice_tools import data_harvester


@guarded("extract_docx")
def extract_docx_node(state: InvoiceState) -> dict[str, Any]:
    harvested = data_harvester(state["file_path"], "docx")
    text, method = harvested["text"], harvested["method"]
    if not text.strip():
        raise ValueError("the DOCX file contains no text")
    audit_repo.save_extraction(state["invoice_id"], method, text)
    return {"raw_text": text, "extraction_method": method}
