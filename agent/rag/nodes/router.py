"""Router node (LLM: LLM_MODEL): structured questions go to SQL, open-ended ones to RAG.

"How many invoices were rejected?" is a database query, not a similarity
search, so it never touches Qdrant or the generation model.

It also works out the retrieval FILTER (the spec's "filter to a specific invoice"):
  - invoice_id passed by the UI (the invoice the auditor is looking at), or
  - an invoice number in the request or in the question ("Why was INV-DE-003 flagged?"), or
  - a vendor id in the question ("What did VEND-004 bill us for?").
"""
from __future__ import annotations

import logging
from typing import Any

from config.rules import build_messages
from config.settings import get_settings
from database import audit_repo
from rag.state import RagState
from services.grounding import is_printed
from services.llm import LLMError, complete_json
from services.observability import traced

log = logging.getLogger(__name__)
REQUIRED_PARAM = {
    "list_by_vendor": "vendor_id",
    "list_by_recommendation": "recommendation",
    "count_by_recommendation": None,
    "invoice_status": "invoice_no",
}


@traced("router", as_type="agent", input_keys=("question", "invoice_id", "invoice_no"))
def router_node(state: RagState) -> dict[str, Any]:
    settings = get_settings()
    question = state["question"]
    try:
        data = complete_json(settings.reasoning_model, build_messages("rag_router", question=question), max_tokens=200)
    except LLMError as exc:
        log.warning("router LLM failed, defaulting to RAG: %s", exc)
        data = {"route": "rag"}

    route, intent = data.get("route"), data.get("intent")
    params = {k: str(data[k]).strip() for k in ("vendor_id", "invoice_no", "recommendation") if data.get(k)}
    for key in ("vendor_id", "invoice_no"):  # a filter the question does not mention would hide the right answer
        if key in params and not is_printed(params[key], question):
            log.info("router: dropping %s=%r, not in the question", key, params.pop(key))
    if state.get("invoice_no") and not params.get("invoice_no"):
        params["invoice_no"] = state["invoice_no"]
    if route != "sql" or intent not in REQUIRED_PARAM:
        route = "rag"
    elif REQUIRED_PARAM[intent] and not params.get(REQUIRED_PARAM[intent]):
        route = "rag"  # the model said SQL but missed the parameter; RAG is the safe default

    invoice_id, unknown_invoice = state.get("invoice_id"), None
    if not invoice_id and params.get("invoice_no"):
        invoice_id = audit_repo.resolve_invoice_number(params["invoice_no"])
        if invoice_id is None:
            unknown_invoice = params["invoice_no"]  # never silently answer from other invoices
    vendor = params.get("vendor_id", "").upper() or None

    return {
        "route": route,
        "intent": intent if route == "sql" else None,
        "params": params,
        "invoice_id": invoice_id,
        "vendor": None if invoice_id else vendor,  # an invoice filter is already more specific
        "unknown_invoice": unknown_invoice,
        "query": question,
        "attempt": 0,
        "top_k": settings.rag_top_k,
        "history": [],
        "best": None,
    }
