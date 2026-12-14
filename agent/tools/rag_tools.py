"""Tools of the RAG agents (names and roles from the spec). All are served by the MCP server and every
agent calls them over MCP (tools/call); see tools/registry.py.

  Tool                       Used by (agent, over MCP)              What it does
  Vector-Indexer Tool        Indexing agent (nodes/index.py)        chunk + embed stored text, write to Qdrant
  Semantic-Retriever Tool    Retrieval agent (rag/nodes/retrieve)   query embedding + filtered vector search
                             and the ADK Invoice Assistant          (the assistant's search: one invoice only)
  Chunk-Ranker Tool          Augmentation agent (rag/nodes/augment) re-rank chunks by relevance
  Response-Synthesizer Tool  Generation agent (rag/nodes/generate)  answer from the context, with citations
  RAG-Evaluator Tool         Reflection agent (rag/nodes/reflect)   RAG triad: answer relevance,
                                                                    groundedness, context relevance

The Vector-Indexer is the only tool that writes (readOnlyHint false on MCP); it accepts only an invoice id
and the two source types, so a caller cannot write anything else into the index.
"""
from __future__ import annotations

import uuid
from typing import Any

from config.rules import build_messages
from config.settings import get_settings
from services import vector_store
from services.embeddings import embed_texts
from services.indexer import index_invoice
from services.llm import complete, complete_json
from services.ranking import rerank
from tools.registry import ToolGuardrailError, agent_tool

TRIAD = ("answer_relevance", "groundedness", "context_relevance")
MAX_TOP_K = 50


def _clamp(value: Any) -> float:
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


@agent_tool("vector_indexer", "Vector-Indexer Tool",
            "Converts an invoice's stored text and audit report into embeddings (Titan) and stores them in the "
            "Qdrant vector database with invoice id, invoice number, vendor, language and source type.",
            agent="Indexing agent", read_only=False, uses_llm=True)
def vector_indexer(invoice_id: str, sources: list[str] | None = None) -> dict[str, Any]:
    try:
        invoice_id = str(uuid.UUID(str(invoice_id)))
    except ValueError as exc:
        raise ToolGuardrailError(f"{invoice_id!r} is not an invoice id") from exc
    chosen = tuple(sources or ("invoice", "report"))
    if not set(chosen) <= {"invoice", "report"}:
        raise ToolGuardrailError("sources may only be 'invoice' and 'report'")
    return {"invoice_id": invoice_id, "chunks": index_invoice(invoice_id, chosen)}


@agent_tool("semantic_retriever", "Semantic-Retriever Tool",
            "Performs semantic search: embeds the query and returns the most similar invoice chunks from Qdrant, "
            "optionally filtered to one invoice id or one vendor id. A filtered search never widens to other "
            "invoices.",
            agent="Retrieval agent / ADK Invoice Assistant", uses_llm=True)
def semantic_retriever(query: str, top_k: int = 12, invoice_id: str | None = None,
                       vendor: str | None = None) -> list[dict[str, Any]]:
    if not (query or "").strip():
        raise ToolGuardrailError("query is empty")
    top_k = max(1, min(int(top_k), MAX_TOP_K))
    vector = embed_texts([query])[0]
    return vector_store.search(vector, limit=top_k, invoice_id=invoice_id, vendor=vendor)


@agent_tool("chunk_ranker", "Chunk-Ranker Tool",
            "Re-ranks retrieved chunks by relevance to the question (0.7 x vector similarity + 0.3 x keyword "
            "overlap, audit reports boosted for 'why' questions), removes duplicates and keeps the best top_k.",
            agent="Augmentation agent")
def chunk_ranker(question: str, candidates: list[dict[str, Any]], top_k: int = 6) -> list[dict[str, Any]]:
    return rerank(question, candidates)[:max(1, min(int(top_k), MAX_TOP_K))]


@agent_tool("response_synthesizer", "Response-Synthesizer Tool",
            "Generates a natural-language answer to the question using only the numbered context, citing "
            "sources as [1], [2]. Says so when the context does not contain the answer.",
            agent="Generation agent", uses_llm=True)
def response_synthesizer(question: str, context: str) -> str:
    messages = build_messages("rag_generate", context=context, question=question)
    return complete(get_settings().rag_model, messages, max_tokens=700)


@agent_tool("rag_evaluator", "RAG-Evaluator Tool",
            "Scores an answer with the RAG triad (answer relevance, groundedness, context relevance, each 0-1) "
            "and returns the average. Raises if the judge model cannot be reached.",
            agent="Reflection agent", uses_llm=True)
def rag_evaluator(question: str, context: str, answer: str) -> dict[str, Any]:
    judged = complete_json(
        get_settings().reasoning_model,
        build_messages("rag_reflect", question=question, context=context or "(none)", answer=answer),
        max_tokens=200,
    )
    scores = {k: _clamp(judged.get(k)) for k in TRIAD}
    return {"scores": scores, "average": round(sum(scores.values()) / len(TRIAD), 3),
            "reason": str(judged.get("reason") or "")[:300]}
