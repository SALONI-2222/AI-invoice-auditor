"""Invoice-Monitor agent (no LLM). Tool: Invoice-Watcher Tool (tools/invoice_tools.py).

Checksums the file, skips anything already in the audit trail, records every
detected file (including duplicates and unsupported types) and sets
`file_type`, which the graph uses to route to the right extractor.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from nodes.common import guarded
from database import audit_repo
from tools.invoice_tools import invoice_watcher
from state import InvoiceState


@guarded("monitor")
def monitor_node(state: InvoiceState) -> dict[str, Any]:
    path = state["file_path"]
    seen = invoice_watcher(path)  # refuses any file outside the incoming folder
    checksum, file_type = seen["checksum"], seen["file_type"]
    update: dict[str, Any] = {
        "file_name": seen["file_name"],
        "checksum": checksum,
        "file_type": file_type,
        "trigger": "initial",
    }

    existing = audit_repo.find_by_checksum(checksum)
    if existing and existing.get("thread_id") == state["thread_id"]:
        # This thread created the invoice and was interrupted (agent restart): carry on processing it.
        update.update({"invoice_id": str(existing["invoice_id"]), "skip_reason": None})
        return update
    if existing:
        update["invoice_id"] = str(existing["invoice_id"])
        if existing["file_path"] == path:
            update["skip_reason"] = "already_processed"  # same file seen again (e.g. after a restart)
        else:
            update["skip_reason"] = "duplicate"  # same content under a different name
            if not audit_repo.file_event_exists(path, checksum, "duplicate"):
                audit_repo.record_file_event(
                    path, checksum, "duplicate",
                    detail=f"same content as {existing['file_path']}", invoice_id=str(existing["invoice_id"]),
                )
        return update

    if file_type == "unsupported":
        if not audit_repo.file_event_exists(path, checksum, "unsupported"):
            audit_repo.record_file_event(path, checksum, "unsupported", detail=f"extension {Path(path).suffix}")
        update["skip_reason"] = "unsupported"
        return update

    invoice_id = str(uuid.uuid4())
    audit_repo.create_invoice(invoice_id, path, update["file_name"], file_type, checksum, state["thread_id"])
    update.update({"invoice_id": invoice_id, "skip_reason": None})
    return update
