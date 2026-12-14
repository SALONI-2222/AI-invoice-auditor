"""Indexing Agent: chunk + embed the stored text and report, write vectors to Qdrant.
Tool: Vector-Indexer Tool (tools/rag_tools.py).

Reads its input from PostgreSQL (via services/indexer.py), so the index can
always be rebuilt from the database. Indexing failures do not fail the audit:
the outcome is already safely recorded; the invoice is marked indexed=false
and can be re-indexed later with POST /admin/reindex.
"""
from __future__ import annotations

import logging
from typing import Any

from nodes.common import guarded
from database import audit_repo
from state import InvoiceState
from tools.rag_tools import vector_indexer

log = logging.getLogger(__name__)


@guarded("index")
def index_node(state: InvoiceState) -> dict[str, Any]:
    invoice_id = state["invoice_id"]
    # On re-validation only the report changed; the invoice text is already indexed.
    sources = ("report",) if state.get("trigger") == "revalidation" else ("invoice", "report")
    warnings = list(state.get("warnings", []))
    try:
        chunks = vector_indexer(invoice_id, list(sources))["chunks"]
        indexed = True
    except Exception as exc:  # noqa: BLE001
        log.warning("indexing failed for %s: %s", invoice_id, exc)
        warnings.append(f"RAG indexing failed ({exc}); run POST /admin/reindex later")
        chunks, indexed = 0, False
    audit_repo.mark_indexed(invoice_id, indexed)
    return {"indexed": indexed, "indexed_chunks": chunks, "warnings": warnings}
