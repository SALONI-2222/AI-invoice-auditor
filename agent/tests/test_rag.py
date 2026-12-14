"""RAG question answering with Nova Lite and Titan faked (no AWS, Qdrant in memory, no Postgres)."""
import hashlib
import json
import math
import re
from types import SimpleNamespace

import litellm
import pytest
from qdrant_client import QdrantClient

from database import audit_repo
from rag.graph import answer_question, build_rag_graph
from rag.nodes.augment import rerank
from services import cache, vector_store

INVOICES = {  # invoice_no -> (invoice_id, vendor, report text)
    "INV-EN-001": ("id-001", "VEND-001", "Recommendation: approve. No discrepancies were found. Total 1551.00 USD."),
    "INV-DE-003": ("id-003", "VEND-004", "Recommendation: review. unit_price_mismatch on line 1: invoice value "
                                         "27.00, ERP value 25.00, deviation 8%."),
    "INV-EN-005": ("id-005", "VEND-006", "Recommendation: review. gst_mismatch: invoice tax 7200.00 vs 4000.00 "
                                         "expected from ERP GST rate 10%."),
    "INV-EN-006": ("id-006", "VEND-001", "Recommendation: review. vendor_name_mismatch: Shady Freight Co vs "
                                         "Global Logistics Ltd."),
    "INV-ES-002": ("id-002", "VEND-003", "Recommendation: approve. Vendor id taken from PO-1003. No discrepancies."),
}


def fake_vector(text):
    v = [0.0] * 1024
    for tok in re.findall(r"[a-z0-9\-]+", text.lower()):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 1024] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class MemoryCache:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = value

    def ping(self):
        return True


@pytest.fixture
def rag(monkeypatch):
    """Index 25 chunks (5 invoices x 5) into an in-memory Qdrant and fake every Bedrock call."""
    calls = {"llm": [], "embed": 0, "judge": [0.9]}

    def fake_completion(model, messages, **kwargs):
        user = messages[-1]["content"]
        calls["llm"].append(model)
        if "Classify the user's question" in user:
            q = user.split("QUESTION:")[-1]
            inv, vend = re.search(r"INV-[A-Z]{2}-\d+", q), re.search(r"VEND-\d+", q)
            if "how many" in q.lower():
                out = {"route": "sql", "intent": "count_by_recommendation"}
            else:
                out = {"route": "rag", "intent": None, "invoice_no": inv and inv.group(0),
                       "vendor_id": vend and vend.group(0)}
            text = json.dumps(out)
        elif "Answer the question using ONLY the context" in user:
            first = user.split("CONTEXT:")[1].strip().splitlines()[1]
            text = f"According to [1]: {first[:150]}"
        elif "RAG triad" in user:
            s = calls["judge"].pop(0) if len(calls["judge"]) > 1 else calls["judge"][0]
            if s is None:
                raise RuntimeError("ThrottlingException")
            text = json.dumps({"answer_relevance": s, "groundedness": s, "context_relevance": s, "reason": "t"})
        elif "Rewrite it as a short search query" in user:
            text = "invoice discrepancy recommendation " + str(len(calls["llm"]))
        else:
            text = "?"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    def fake_embedding(model, input, **kwargs):
        calls["embed"] += 1
        return SimpleNamespace(data=[{"embedding": fake_vector(t)} for t in input])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "embedding", fake_embedding)
    monkeypatch.setattr(audit_repo, "resolve_invoice_number",
                        lambda no: INVOICES.get(no.upper(), (None,))[0])
    monkeypatch.setattr(audit_repo, "query_counts_by_recommendation",
                        lambda: [{"outcome": "review", "invoices": 3}, {"outcome": "approve", "invoices": 2}])
    cache.set_client(MemoryCache())
    vector_store._client = QdrantClient(location=":memory:")
    vector_store.ensure_collection()
    points = []
    for no, (iid, vendor, report) in INVOICES.items():
        texts = [f"[invoice {no} | vendor {vendor}] Audit report: {report}"] + \
                [f"[invoice {no} | vendor {vendor}] Invoice text part {i}: line items, totals and terms." for i in range(4)]
        for i, text in enumerate(texts):
            points.append((vector_store.point_id(iid, "report" if i == 0 else "invoice", i), fake_vector(text),
                           {"invoice_id": iid, "invoice_no": no, "chunk_text": text,
                            "source_type": "report" if i == 0 else "invoice", "vendor": vendor}))
    vector_store.upsert(points)
    calls["embed"] = 0
    yield calls
    cache.set_client(None)
    vector_store._client = None


def ask(question, **kw):
    return answer_question(build_rag_graph(), question, **kw)


def test_answer_passes_first_time_and_is_filtered_to_the_invoice(rag):
    out = ask("Why was invoice INV-DE-003 flagged?")
    assert out["route"] == "rag" and out["attempts"] == 1 and not out["low_confidence"]
    assert out["filter"]["invoice_id"] == "id-003"
    assert {s["invoice_no"] for s in out["sources"]} == {"INV-DE-003"}
    assert "27.00" in out["answer"] and out["sources"][0]["source_type"] == "report"
    assert all(s["text"].startswith("[invoice INV-DE-003") for s in out["sources"])  # contexts exposed for eval/
    assert set(rag["llm"]) == {"bedrock/amazon.nova-lite-v1:0"}  # every LLM call is Nova Lite


def test_low_score_retries_then_passes(rag):
    rag["judge"][:] = [0.5, 0.9]
    out = ask("Which invoices have problems?")
    assert out["attempts"] == 2 and out["score"] == 0.9 and not out["low_confidence"]


def test_never_passing_stops_after_three_retries(rag):
    rag["judge"][:] = [0.3]
    out = ask("Which invoices have problems?")
    assert out["attempts"] == 4 and out["low_confidence"] and out["score"] == 0.3


def test_same_context_on_retry_stops_early(rag):
    rag["judge"][:] = [0.3]
    out = ask("What does INV-DE-003 say?")  # only 5 chunks for this invoice: retry 1 already has them all
    assert out["attempts"] == 2 and out["low_confidence"]


def test_judge_failure_returns_answer_flagged(rag):
    rag["judge"][:] = [None]
    out = ask("Why was INV-EN-005 flagged?")
    assert out["attempts"] == 1 and out["low_confidence"] and out["answer"]


def test_vendor_filter(rag):
    out = ask("What did VEND-004 invoice?")
    assert out["filter"]["vendor"] == "VEND-004"
    assert {s["invoice_no"] for s in out["sources"]} == {"INV-DE-003"}


def test_invoice_no_from_the_ui(rag):
    out = ask("Summarise this invoice", invoice_no="INV-EN-005")
    assert {s["invoice_no"] for s in out["sources"]} == {"INV-EN-005"}


def test_structured_question_uses_sql_not_rag(rag):
    out = ask("How many invoices were rejected?")
    assert out["route"] == "sql" and "| review | 3 |" in out["answer"]
    assert rag["embed"] == 0  # never touched Qdrant


def test_repeated_question_is_served_from_redis(rag):
    first = ask("Why was invoice INV-DE-003 flagged?")
    llm_calls, embed_calls = len(rag["llm"]), rag["embed"]
    second = ask("Why was invoice INV-DE-003 flagged?")
    assert second["answer"] == first["answer"]
    assert (len(rag["llm"]), rag["embed"]) == (llm_calls, embed_calls)  # no Bedrock calls at all


def test_rerank_prefers_reports_for_why_questions():
    candidates = [
        {"chunk_text": "invoice INV-1 text lines", "score": 0.80, "source_type": "invoice"},
        {"chunk_text": "INV-1 flagged unit price mismatch", "score": 0.75, "source_type": "report"},
        {"chunk_text": "invoice INV-1 text lines", "score": 0.80, "source_type": "invoice"},  # duplicate
    ]
    ranked = rerank("Why was INV-1 flagged?", candidates)
    assert ranked[0]["source_type"] == "report" and len(ranked) == 2


def test_every_rag_step_is_checkpointed(rag):
    from langgraph.checkpoint.memory import InMemorySaver

    from workflow import checkpoint_history

    graph = build_rag_graph(InMemorySaver())  # the app uses PostgresSaver; same LangGraph interface
    out = answer_question(graph, "Why was invoice INV-DE-003 flagged?")
    steps = [s["completed"] for s in checkpoint_history(graph, out["thread_id"]) if s["completed"]]
    assert steps == [["__start__"], ["router"], ["retrieve"], ["augment"], ["generate"], ["reflect"]]


def test_unindexed_invoice_never_answers_from_other_invoices(rag):
    from services import vector_store as vs
    vs.delete_points("id-005")  # INV-EN-005 exists in the audit trail but has no chunks in Qdrant
    calls_before = len(rag["llm"])
    out = ask("Why was INV-EN-005 flagged?")
    assert out["sources"] == [] and out["low_confidence"] and "no indexed text" in out["answer"]
    assert len(rag["llm"]) - calls_before == 1  # only the router; no generation, no judge


def test_unknown_invoice_number(rag):
    out = ask("Why was INV-XX-999 flagged?")
    assert out["answer"] == "I could not find invoice INV-XX-999 among the processed invoices."
    assert out["sources"] == [] and rag["embed"] == 0


def test_router_drops_a_vendor_filter_the_question_does_not_mention(rag, monkeypatch):
    """A small model may copy the prompt's example vendor id; that filter would hide the right invoices."""
    real = litellm.completion

    def router_adds_vendor(model, messages, **kwargs):
        if "Classify the user's question" in messages[-1]["content"]:
            text = json.dumps({"route": "rag", "intent": None, "invoice_no": None, "vendor_id": "VEND-001"})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
        return real(model, messages, **kwargs)

    monkeypatch.setattr(litellm, "completion", router_adds_vendor)
    out = ask("Which invoices have a GST problem?")
    assert out["filter"]["vendor"] is None
    assert len({s["invoice_no"] for s in out["sources"]}) > 1
