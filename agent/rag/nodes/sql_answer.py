"""Answers structured questions directly from PostgreSQL with fixed, parameterised queries.

No free-form text-to-SQL: the LLM only picks an intent and parameters, so it
can never run arbitrary SQL against the audit trail.
"""
from __future__ import annotations

from typing import Any

from rag.state import RagState
from database import audit_repo


def _table(rows: list[dict]) -> str:
    if not rows:
        return "No matching invoices."
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def sql_answer_node(state: RagState) -> dict[str, Any]:
    intent, params = state.get("intent"), state.get("params", {})
    if intent == "list_by_vendor":
        rows = audit_repo.query_invoices_by_vendor(params["vendor_id"])
        answer = f"Invoices from vendor {params['vendor_id']} ({len(rows)}):\n\n{_table(rows)}"
    elif intent == "list_by_recommendation":
        rec = str(params["recommendation"]).lower()
        rows = audit_repo.query_invoices_by_recommendation(rec)
        answer = f"Invoices with recommendation '{rec}' ({len(rows)}):\n\n{_table(rows)}"
    elif intent == "count_by_recommendation":
        answer = "Invoices by outcome:\n\n" + _table(audit_repo.query_counts_by_recommendation())
    else:  # invoice_status
        row = audit_repo.query_invoice_status(params["invoice_no"])
        answer = _table([row]) if row else f"Invoice {params['invoice_no']} has not been processed."
    return {
        "final_answer": answer,
        "final_sources": [{"type": "sql", "intent": intent, "params": params}],
        "final_score": None,
        "low_confidence": False,
    }
