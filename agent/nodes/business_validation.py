"""Business Validation Agent (no LLM).

Compares the invoice with the ERP records fetched by the fetch_erp node
(PO lines, vendor master, SKU master) using the tolerances in rules.yaml,
and writes one discrepancy row per mismatched field. It makes no network
calls itself and never queries the erp schema.

Also checks the audit trail for the same invoice number from the same vendor
in a different file: the checksum catches identical files, this catches the
same bill re-sent as a new scan (double billing).
Tool: Business Validation Tool (tools/invoice_tools.py).
"""
from __future__ import annotations

from typing import Any

from database import audit_repo
from nodes.common import guarded
from services.discrepancy import make_issue
from state import InvoiceState
from tools.invoice_tools import business_validator


@guarded("business_validation")
def business_validation_node(state: InvoiceState) -> dict[str, Any]:
    header = state.get("invoice", {})
    erp = state.get("erp") or {"unavailable": "ERP details were not fetched"}
    issues = business_validator(header, state.get("line_items", []), erp)

    if header.get("invoice_no"):
        others = audit_repo.find_same_invoice_number(state["invoice_id"], header["invoice_no"],
                                                     header.get("vendor_id"))
        if others:
            names = ", ".join(o["file_name"] for o in others)
            issues.append(make_issue("business", "duplicate_invoice_number", "invoice_no", "high",
                                     f"Invoice number {header['invoice_no']} from this vendor was already "
                                     f"received in: {names}", invoice_value=header["invoice_no"]))

    audit_repo.save_discrepancies(state["invoice_id"], state["run_id"], issues)
    return {"business_issues": issues}
