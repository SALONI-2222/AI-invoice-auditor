"""Augmentation Agent: re-ranks retrieved chunks and assembles a numbered context.
Tool: Chunk-Ranker Tool (tools/rag_tools.py -> services/ranking.py).

Re-rank score = 0.7 x vector similarity + 0.3 x keyword overlap with the
question, plus a small boost for report chunks when the question asks "why"
(an invoice is flagged in its report, not in its own text).

The context holds the best `top_k` chunks. top_k starts at RAG_TOP_K (6) and the
rewrite node adds 4 on every retry, so each retry gives the generator MORE
evidence instead of the same chunks again.
"""
from __future__ import annotations

import hashlib
from typing import Any

from rag.state import RagState
from services.observability import traced
from services.ranking import rerank  # noqa: F401  (re-exported: tests and older code import it from here)
from tools.rag_tools import chunk_ranker

MAX_CONTEXT_CHUNKS = 24  # hard cap so the prompt stays small


@traced("augment", as_type="chain", input_keys=("question", "top_k"))
def augment_node(state: RagState) -> dict[str, Any]:
    top = chunk_ranker(state["question"], state.get("candidates", []), min(MAX_CONTEXT_CHUNKS, state["top_k"]))
    blocks, sources = [], []
    for i, chunk in enumerate(top, start=1):
        blocks.append(f"[{i}] ({chunk.get('source_type')}, invoice {chunk.get('invoice_no')})\n{chunk['chunk_text']}")
        sources.append({"ref": i, "invoice_id": chunk.get("invoice_id"), "invoice_no": chunk.get("invoice_no"),
                        "source_type": chunk.get("source_type"), "score": chunk["rerank_score"],
                        "text": chunk["chunk_text"]})  # the exact context, shown under the answer
    # Which chunks were used (order-independent): lets the reflect node spot a retry that found nothing new.
    context_key = hashlib.sha256("\n".join(sorted(c["chunk_text"] for c in top)).encode("utf-8")).hexdigest()[:16]
    return {"context": "\n\n".join(blocks), "sources": sources, "context_key": context_key}
