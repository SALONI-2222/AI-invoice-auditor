"""Re-ranking of retrieved chunks (used by the Chunk-Ranker Tool).

Re-rank score = 0.7 x vector similarity + 0.3 x keyword overlap with the question, plus a small
boost for report chunks when the question asks "why" (an invoice is flagged in its report, not in
its own text). Duplicate chunks are dropped.
"""
from __future__ import annotations

import re
from typing import Any

WHY_WORDS = {"why", "flag", "flagged", "discrepancy", "discrepancies", "reject", "rejected", "review", "mismatch"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9\-]+", text.lower()) if len(t) > 2}


def rerank(question: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    q_tokens = _tokens(question)
    wants_report = bool(q_tokens & WHY_WORDS)
    seen, ranked = set(), []
    for cand in candidates:
        text = cand.get("chunk_text", "")
        if text in seen:
            continue
        seen.add(text)
        overlap = len(q_tokens & _tokens(text)) / max(len(q_tokens), 1)
        score = 0.7 * cand.get("score", 0.0) + 0.3 * overlap
        if wants_report and cand.get("source_type") == "report":
            score += 0.1
        ranked.append({**cand, "rerank_score": round(score, 4)})
    # Ties are broken by stable keys: Qdrant may return equal scores in any order, and a context that
    # changes order between two identical questions would miss the Redis cache.
    return sorted(ranked, key=lambda c: (-c["rerank_score"], c.get("invoice_no") or "", c.get("source_type") or "",
                                         c.get("chunk_index") or 0, c.get("chunk_text", "")))
