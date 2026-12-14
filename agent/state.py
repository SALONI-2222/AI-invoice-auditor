"""The shared state that flows through the invoice processing graph.

Every node receives the full state and returns ONLY the keys it changed.
All values are JSON-friendly (str / float / list / dict) so the LangGraph
PostgreSQL checkpointer can serialise them. Money travels as strings like
"1234.50" and is converted to Decimal inside nodes when calculating.
"""
from __future__ import annotations

from typing import Any, Literal, TypedDict


class LineItem(TypedDict, total=False):
    line_number: int
    item_code: str | None
    description: str | None
    qty: str | None
    unit_price: str | None
    total: str | None


class InvoiceState(TypedDict, total=False):
    # --- input
    mode: Literal["process", "revalidate"]
    file_path: str
    thread_id: str

    # --- monitor
    file_name: str
    file_type: Literal["pdf", "docx", "image", "unsupported"]
    checksum: str
    invoice_id: str
    skip_reason: str | None  # duplicate | already_processed | unsupported

    # --- extract
    raw_text: str
    extraction_method: str

    # --- translate
    source_language: str
    translated_text: str
    translation_confidence: float

    # --- parse
    invoice: dict[str, Any]  # header fields named as in rules.yaml (invoice_no, total_amount, ...)
    line_items: list[LineItem]
    extras: dict[str, Any]

    # --- fetch_erp (PO, vendor and SKU records from mock-erp; see services/erp_fetcher.py)
    erp: dict[str, Any]

    # --- validation
    trigger: Literal["initial", "revalidation"]
    run_id: int
    data_issues: list[dict[str, Any]]
    business_issues: list[dict[str, Any]]

    # --- report
    validation_status: str
    recommendation: str
    reasons: list[str]
    summary: str
    report_paths: dict[str, str]

    # --- index
    indexed: bool
    indexed_chunks: int

    # --- non-fatal problems (shown in the report, e.g. "LLM parse failed, used regex fallback")
    warnings: list[str]

    # --- errors
    error: str | None
    failed_step: str | None
