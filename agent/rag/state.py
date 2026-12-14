"""State for the question-answering graph (RAG + structured SQL route)."""
from __future__ import annotations

from typing import Any, Literal, TypedDict


class RagState(TypedDict, total=False):
    question: str
    invoice_id: str | None  # optional filter: restrict retrieval to one invoice (audit invoice_id)
    invoice_no: str | None  # optional: the printed invoice number, resolved to invoice_id by the router

    # router
    route: Literal["sql", "rag"]
    intent: str | None
    params: dict[str, Any]
    vendor: str | None  # optional retrieval filter, e.g. VEND-004
    unknown_invoice: str | None  # an invoice number was named but no processed invoice has it

    # retrieval loop
    query: str
    attempt: int
    top_k: int
    candidates: list[dict[str, Any]]
    context: str
    context_key: str  # fingerprint of WHICH chunks were used (order-independent)
    sources: list[dict[str, Any]]
    answer: str

    # reflection (RAG triad)
    scores: dict[str, float] | None
    avg_score: float | None
    best: dict[str, Any] | None  # best answer seen so far across attempts
    history: list[dict[str, Any]]

    # output
    final_answer: str
    final_sources: list[dict[str, Any]]
    final_score: float | None
    low_confidence: bool
