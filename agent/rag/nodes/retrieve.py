"""Retrieval Agent: embeds the query (Titan, cached in Redis) and searches Qdrant.
Tool: Semantic-Retriever Tool (tools/rag_tools.py).

Filtered to one invoice or one vendor when the router found one. A filtered
search that finds nothing returns NOTHING; it never widens to other invoices,
because an answer about the wrong invoice is worse than no answer.
"""
from __future__ import annotations

from typing import Any

from rag.state import RagState
from services.observability import traced
from tools.rag_tools import semantic_retriever


@traced("retrieve", as_type="retriever", input_keys=("query", "invoice_id", "vendor", "top_k"))
def retrieve_node(state: RagState) -> dict[str, Any]:
    if state.get("unknown_invoice"):
        return {"candidates": []}  # the named invoice does not exist; nothing to search
    limit = state["top_k"] * 2  # fetch extra; the augment node re-ranks and keeps the best
    candidates = semantic_retriever(state["query"], top_k=limit, invoice_id=state.get("invoice_id"),
                                    vendor=state.get("vendor"))
    return {"candidates": candidates}
