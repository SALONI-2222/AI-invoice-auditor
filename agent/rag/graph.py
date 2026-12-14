"""Question-answering graph.

    START -> router --sql--> sql_answer -> END
                    --rag--> retrieve -> augment -> generate -> reflect --done--> END
                                ^                                  |
                                +------------ rewrite <---retry----+   (max rag_max_retries)

Every LLM call uses LLM_MODEL (Nova Lite on Bedrock, or a local Ollama model) through LiteLLM and is cached
in Redis by prompt hash, and the query embedding is cached too, so asking the
same question again over the same index is answered from Redis, not the model.

Agents and their tools (spec names):
  router      routes structured questions to SQL, open-ended ones to RAG
  retrieve    Retrieval agent      - Semantic-Retriever Tool
  augment     Augmentation agent   - Chunk-Ranker Tool
  generate    Generation agent     - Response-Synthesizer Tool
  reflect     Reflection agent     - RAG-Evaluator Tool (RAG triad > 0.7, else retry, max 3)
  (index)     Indexing agent       - Vector-Indexer Tool, in the processing graph (nodes/index.py)

RAI guardrails around the graph: the question is checked BEFORE any model sees it (prompt injection,
requests for secrets, harmful requests, length); the answer is checked after (sensitive values masked,
uncited answers flagged). The whole question is one Langfuse trace with the triad as scores.
"""
from __future__ import annotations

import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from rag.nodes.augment import augment_node
from rag.nodes.generate import generate_node
from rag.nodes.reflect import reflect_node, route_after_reflect
from rag.nodes.retrieve import retrieve_node
from rag.nodes.rewrite import rewrite_node
from rag.nodes.router import router_node
from rag.nodes.sql_answer import sql_answer_node
from rag.state import RagState
from database.checkpointer import durability_for
from services import guardrails, observability


def build_rag_graph(checkpointer=None):
    g = StateGraph(RagState)
    g.add_node("router", router_node)
    g.add_node("sql_answer", sql_answer_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("augment", augment_node)
    g.add_node("generate", generate_node)
    g.add_node("reflect", reflect_node)
    g.add_node("rewrite", rewrite_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: s["route"], {"sql": "sql_answer", "rag": "retrieve"})
    g.add_edge("sql_answer", END)
    g.add_edge("retrieve", "augment")
    g.add_edge("augment", "generate")
    g.add_edge("generate", "reflect")
    g.add_conditional_edges("reflect", route_after_reflect, {"done": END, "retry": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    return g.compile(checkpointer=checkpointer)  # PostgresSaver in the app: every step is checkpointed


def blocked_answer(result: guardrails.GuardrailResult) -> dict[str, Any]:
    return {"thread_id": None, "answer": result.message, "route": "blocked", "filter": {}, "sources": [],
            "score": None, "scores": None, "attempts": 0, "low_confidence": False,
            "guardrail": result.as_dict(), "blocked": True}


def answer_question(graph, question: str, invoice_id: str | None = None,
                    invoice_no: str | None = None) -> dict[str, Any]:
    check = guardrails.check_question(question)
    if not check.allowed:
        guardrails.record("question", check, invoice_id=invoice_id)
        return blocked_answer(check)  # never reaches a model, Qdrant or the database

    thread_id = f"ask-{uuid.uuid4()}"
    with observability.observe("rag.ask", as_type="agent", input=question,
                               metadata={"thread_id": thread_id, "invoice_no": invoice_no}) as trace:
        state = graph.invoke(
            {"question": check.text, "invoice_id": invoice_id, "invoice_no": invoice_no},
            config={"configurable": {"thread_id": thread_id}},
            **durability_for(graph),  # "sync": each step's checkpoint is committed before the next step starts
        )
        answer = guardrails.check_answer(state.get("final_answer") or "", state.get("final_sources", []))
        if answer.flags:
            guardrails.record("answer", answer.flags, invoice_id=state.get("invoice_id"))
        observability.update(trace, output=answer.text)
        for name, value in (state.get("scores") or {}).items():
            observability.score(name, value)
    return {
        "thread_id": thread_id,
        "answer": answer.text if answer.text is not None else state.get("final_answer"),
        "route": state.get("route"),
        "filter": {"invoice_id": state.get("invoice_id"), "vendor": state.get("vendor")},
        "sources": state.get("final_sources", []),
        "score": state.get("final_score"),
        "scores": state.get("scores"),
        "attempts": state.get("attempt", 0),
        "low_confidence": state.get("low_confidence", False),
        "guardrail": answer.as_dict(),
        "blocked": False,
    }
