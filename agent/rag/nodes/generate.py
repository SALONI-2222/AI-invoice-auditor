"""Generation Agent: answers from the assembled context through LiteLLM.
Tool: Response-Synthesizer Tool (tools/rag_tools.py). Model: RAG_MODEL (defaults to LLM_MODEL; the spec's
model selection names Cohere Command R+, with automatic fallback to LLM_MODEL)."""
from __future__ import annotations

from typing import Any

from rag.state import RagState
from services.observability import traced
from tools.rag_tools import response_synthesizer

NOT_FOUND = "I could not find that in the processed invoices."


def no_context_answer(state: RagState) -> str:
    if state.get("unknown_invoice"):
        return f"I could not find invoice {state['unknown_invoice']} among the processed invoices."
    if state.get("invoice_id"):
        return ("That invoice has no indexed text yet, so I cannot answer from its documents. "
                "Rebuild the search index (System page) and ask again.")
    if state.get("vendor"):
        return f"I found no indexed invoices for vendor {state['vendor']}."
    return NOT_FOUND


@traced("generate", as_type="agent", input_keys=("question",))
def generate_node(state: RagState) -> dict[str, Any]:
    if not state.get("context"):
        return {"answer": no_context_answer(state)}  # no LLM call: nothing to ground an answer on
    return {"answer": response_synthesizer(state["question"], state["context"])}
