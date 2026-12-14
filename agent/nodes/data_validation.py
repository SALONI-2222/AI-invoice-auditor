"""Invoice Data Validation Agent.

Opens a validation run, checks completeness, data types, currency and the
invoice's own arithmetic against config/rules.yaml, and writes one
discrepancy row per problem. Maths is deterministic Decimal arithmetic.
Tool: Data Validation Tool (tools/invoice_tools.py).

Instructions found inside the invoice text by the RAI document guardrail (parse_fields) become a
"suspicious_content" discrepancy here, so such an invoice always goes to a human.
"""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from services.discrepancy import make_issue
from tools.invoice_tools import data_validator
from state import InvoiceState


@guarded("data_validation")
def data_validation_node(state: InvoiceState) -> dict[str, Any]:
    invoice_id = state["invoice_id"]
    run_id = audit_repo.start_run(invoice_id, state.get("trigger", "initial"), state.get("thread_id"))
    extras = state.get("extras", {}) or {}
    issues = data_validator(state.get("invoice", {}), state.get("line_items", []), extras)
    for flag in extras.get("guardrail_flags") or []:
        issues.append(make_issue("data", "suspicious_content", "raw_text", "high",
                                 f"The invoice text contains an instruction to the system: \"{flag['match']}\". "
                                 f"It was ignored; a person must check this invoice.",
                                 invoice_value=flag["match"]))
    audit_repo.save_discrepancies(invoice_id, run_id, issues)
    if state.get("trigger") != "revalidation":
        audit_repo.set_status(invoice_id, "validated")
    return {"run_id": run_id, "data_issues": issues}
