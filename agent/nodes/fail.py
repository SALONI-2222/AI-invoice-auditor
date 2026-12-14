"""Terminal failure node: records which step failed and why, so nothing fails silently."""
from __future__ import annotations

import logging
from typing import Any

from database import audit_repo
from state import InvoiceState

log = logging.getLogger(__name__)


def fail_node(state: InvoiceState) -> dict[str, Any]:
    step, error = state.get("failed_step") or "unknown", state.get("error") or "unknown error"
    invoice_id = state.get("invoice_id")
    log.error("invoice %s failed at %s: %s", invoice_id or state.get("file_path"), step, error)
    try:
        if invoice_id and state.get("trigger") == "revalidation":
            # the invoice itself is still valid; only this re-validation attempt failed
            audit_repo.record_file_event(state.get("file_path") or "", state.get("checksum"), "failed",
                                         f"revalidation {step}: {error}", invoice_id=invoice_id)
        elif invoice_id:
            audit_repo.mark_failed(invoice_id, step, error)
        elif state.get("file_path"):
            audit_repo.record_file_event(state["file_path"], state.get("checksum"), "failed", f"{step}: {error}")
    except Exception:  # noqa: BLE001 - the database itself may be the failure
        log.exception("could not record failure in the audit trail")
    return {}
