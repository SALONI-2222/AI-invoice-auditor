"""Fetch ERP Details node (no LLM). Tool: ERP Lookup Tool (over MCP).

Looks up the PO, the vendor and every SKU on the invoice with the ERP Lookup Tool (which reads
mock-erp over HTTP) and puts them in the state as `erp`, ready for validation.

If the invoice does not print a vendor id (the spec only promises a vendor
NAME), the vendor id is taken from the PO. That is recorded as a derived field
in `extracted_raw` and in the report warnings, so the audit shows where it
came from; the business validation agent then checks that the printed vendor
name matches the ERP vendor name.
"""
from __future__ import annotations

from typing import Any

from database import audit_repo
from nodes.common import guarded
from services.erp_fetcher import fetch_erp_context
from state import InvoiceState
from tools.invoice_tools import erp_lookup
from tools.registry import ToolGuardrailError


def lookup(kind: str, record_id: str) -> dict[str, Any] | None:
    """ERP Lookup Tool. An id the tool's guardrail refuses (not an ERP id format) cannot exist in the ERP."""
    try:
        return erp_lookup(kind, record_id)
    except ToolGuardrailError:
        return None


@guarded("fetch_erp")
def fetch_erp_node(state: InvoiceState) -> dict[str, Any]:
    header = dict(state.get("invoice", {}))
    extras = dict(state.get("extras", {}))
    warnings = list(state.get("warnings", []))

    erp = fetch_erp_context(header, state.get("line_items", []), lookup=lookup)

    if erp["vendor_id_from_po"]:
        header["vendor_id"] = erp["vendor_id_from_po"]
        derived = dict(extras.get("derived_fields") or {})
        derived["vendor_id"] = f"taken from {erp['po_number']} in the ERP (not printed on the invoice)"
        extras["derived_fields"] = derived
        warnings.append(f"Vendor id {erp['vendor_id_from_po']} was not on the invoice; taken from {erp['po_number']}")
        if state.get("trigger") != "revalidation":
            audit_repo.save_derived_vendor(state["invoice_id"], erp["vendor_id_from_po"], extras)
    if erp["unavailable"]:
        warnings.append(f"ERP service unavailable: {erp['unavailable']}")

    return {"erp": erp, "invoice": header, "extras": extras, "warnings": warnings}
