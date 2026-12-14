"""Entry node for re-validation (after an auditor correction). No LLM, no OCR.

Loads the stored extraction from PostgreSQL, overlays the human corrections and
hands the result to the validation agents. Nothing is re-extracted.
"""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from services.corrections import apply_corrections
from config.rules import get_rules
from state import InvoiceState


@guarded("load_for_revalidation")
def load_for_revalidation_node(state: InvoiceState) -> dict[str, Any]:
    invoice_id = state["invoice_id"]
    loaded = audit_repo.load_invoice(invoice_id)
    if loaded is None:
        raise KeyError(f"invoice {invoice_id} not found")
    row = loaded["row"]
    corrections = audit_repo.load_corrections(invoice_id)
    header, lines, applied = apply_corrections(loaded["header"], loaded["line_items"], corrections, get_rules())
    extras = dict(row.get("extracted_raw") or {})
    if header.get("currency"):
        extras.pop("currency_raw", None)  # a human supplied a valid currency
    confidence = row.get("translation_confidence")
    return {
        "trigger": "revalidation",
        "file_name": row["file_name"],
        "file_path": row["file_path"],
        "checksum": row["file_checksum"],
        "source_language": row.get("source_language") or "en",
        "translation_confidence": float(confidence) if confidence is not None else 1.0,
        "invoice": header,
        "line_items": lines,
        "extras": extras,
        "warnings": [f"Re-validation with {len(applied)} human correction(s) applied"] if applied else [],
    }
