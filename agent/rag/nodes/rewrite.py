"""Rewrites the search query before a retry and widens retrieval (bigger top_k)."""
from __future__ import annotations

from typing import Any

from config.settings import get_settings
from rag.state import RagState
from services.llm import LLMError, complete
from config.rules import build_messages
from services.observability import traced


@traced("rewrite", as_type="chain", input_keys=("question", "query"))
def rewrite_node(state: RagState) -> dict[str, Any]:
    settings = get_settings()
    try:
        query = complete(
            settings.reasoning_model,
            build_messages("rag_rewrite", question=state["question"], previous_query=state.get("query", "")),
            max_tokens=80,
        ).strip().strip('"')
    except LLMError:
        query = ""
    return {"query": query or state["question"], "top_k": state["top_k"] + 4}
