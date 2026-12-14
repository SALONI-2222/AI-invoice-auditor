"""Reflection Agent: scores the answer with the RAG triad and decides accept vs retry.
Tool: RAG-Evaluator Tool (tools/rag_tools.py).

avg(answer_relevance, groundedness, context_relevance) > threshold (0.7) -> show it.
Otherwise retrieve again (rewritten query, bigger top_k), at most rag_max_retries
times (so at most 1 + 3 = 4 generations). It also stops early when a retry
retrieved exactly the same context as the attempt before, because the cached,
temperature-0 answer and score cannot change. If no attempt passes, the best-
scoring answer is returned with low_confidence = true so the UI can warn the auditor.
"""
from __future__ import annotations

import logging
from typing import Any

from config.settings import get_settings
from rag.state import RagState
from services import observability
from services.llm import LLMError
from tools.rag_tools import rag_evaluator

log = logging.getLogger(__name__)


@observability.traced("reflect", as_type="evaluator", input_keys=("question", "answer"))
def reflect_node(state: RagState) -> dict[str, Any]:
    settings = get_settings()
    attempt = state.get("attempt", 0) + 1
    if not state.get("context") and (state.get("unknown_invoice") or state.get("invoice_id") or state.get("vendor")):
        # A filtered search found nothing: retrying cannot help and there is nothing to judge.
        return {"attempt": attempt, "scores": None, "avg_score": None, "final_answer": state.get("answer", ""),
                "final_sources": [], "final_score": None, "low_confidence": True}
    try:
        judged = rag_evaluator(state["question"], state.get("context") or "(none)", state.get("answer", ""))
        scores, avg = judged["scores"], judged["average"]
    except LLMError as exc:
        # Without a judge we cannot score; stop retrying (it would not help) and flag the answer.
        log.warning("reflection judge failed: %s", exc)
        scores, avg = None, None

    context_key = state.get("context_key")
    current = {"answer": state.get("answer", ""), "sources": state.get("sources", []), "score": avg,
               "scores": scores, "query": state.get("query"), "context_key": context_key}
    previous = state.get("history", [])
    # The retry retrieved exactly the same chunks as last time: no new evidence, so the answer cannot improve.
    stale = bool(previous) and previous[-1].get("context_key") == context_key
    best = state.get("best")
    if best is None or (avg is not None and (best["score"] is None or avg > best["score"])):
        best = current
    history = list(state.get("history", [])) + [current]

    passed = avg is not None and avg > settings.rag_score_threshold
    done = passed or avg is None or stale or attempt > settings.rag_max_retries
    update: dict[str, Any] = {"attempt": attempt, "scores": scores, "avg_score": avg, "best": best,
                              "history": history}
    if done:
        chosen = current if passed else best
        update.update({
            "final_answer": chosen["answer"],
            "final_sources": chosen["sources"],
            "final_score": chosen["score"],
            "low_confidence": not passed,
        })
    return update


def route_after_reflect(state: RagState) -> str:
    return "done" if state.get("final_answer") is not None else "retry"
