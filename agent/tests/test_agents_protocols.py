"""Tools, MCP and A2A: the LangGraph Reporting agent talks to the Google ADK Insight Reporter over A2A,
and the ADK agent discovers its tools on the MCP server. Real servers on free local ports; the model
is a fake ADK BaseLlm, so no AWS is needed."""
import json
import socket
from typing import AsyncGenerator

import httpx
import pytest

from config.settings import get_settings
from database import audit_repo
from services import a2a_client, sidecars
from tools.registry import REGISTRY, ToolGuardrailError, load_all

SPEC_TOOLS = {
    "invoice_watcher": "Invoice-Watcher Tool", "data_harvester": "Data Harvester Tool",
    "lang_bridge": "Lang-Bridge Tool", "data_validator": "Data Validation Tool",
    "business_validator": "Business Validation Tool", "insight_reporter": "Insight Reporter Tool",
    "vector_indexer": "Vector-Indexer Tool", "semantic_retriever": "Semantic-Retriever Tool",
    "chunk_ranker": "Chunk-Ranker Tool", "response_synthesizer": "Response-Synthesizer Tool",
    "rag_evaluator": "RAG-Evaluator Tool",
}
FACTS = {"invoice_id": "11111111-1111-1111-1111-111111111111",
         "invoice": {"invoice_no": "INV-DE-003", "vendor_id": "VEND-004"},
         "discrepancies": [{"code": "unit_price_mismatch", "field_name": "unit_price", "line_number": 1,
                            "invoice_value": "27.00", "erp_value": "25.00", "severity": "medium"}],
         "missing_fields": [], "recommendation": "review", "reasons": ["unit_price_mismatch on unit_price -> review"],
         "translation_confidence": 0.96}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_registry_has_every_tool_named_in_the_spec():
    load_all()
    assert {name: REGISTRY[name].title for name in SPEC_TOOLS} == SPEC_TOOLS


def test_every_tool_is_published_on_mcp_and_only_the_indexer_writes():
    load_all()
    published = {n for n, s in REGISTRY.items() if s.mcp}
    assert published == set(REGISTRY) and set(SPEC_TOOLS) <= published
    assert {n for n in published if not REGISTRY[n].read_only} == {"vector_indexer"}


def test_file_tools_only_read_inside_the_incoming_folder(tmp_path, monkeypatch):
    from tools.invoice_tools import invoice_watcher

    monkeypatch.setattr(get_settings(), "incoming_dir", str(tmp_path))
    invoice = tmp_path / "a.pdf"
    invoice.write_bytes(b"%PDF-1.4 test")
    assert invoice_watcher(str(invoice))["file_type"] == "pdf"
    with pytest.raises(ToolGuardrailError):
        invoice_watcher("/etc/passwd")
    with pytest.raises(ToolGuardrailError):
        invoice_watcher(str(tmp_path / ".." / "outside.pdf"))


def test_erp_lookup_rejects_odd_ids():
    from tools.invoice_tools import erp_lookup

    with pytest.raises(ToolGuardrailError):
        erp_lookup("po", "1; DROP TABLE x")
    with pytest.raises(ToolGuardrailError):
        erp_lookup("customers", "PO-1001")


@pytest.fixture
def servers(monkeypatch):
    """MCP server + ADK Insight Reporter (fake model) over A2A, on free ports."""
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    from adk_agents.reporter import build_a2a_app, build_agent
    from tools.mcp_server import build_mcp_app

    seen = {"tools": None, "history_args": None}

    def fake_history(vendor_id, exclude_invoice_id=None):
        seen["history_args"] = (vendor_id, exclude_invoice_id)
        return {"vendor_id": vendor_id, "other_invoices": 2, "outcomes": {"review": 2},
                "frequent_discrepancies": {"unit_price_mismatch": 2}}

    monkeypatch.setattr(audit_repo, "vendor_history", fake_history)
    monkeypatch.setattr(audit_repo, "record_guardrail_event", lambda *a, **k: None)

    class FakeReporterModel(BaseLlm):
        model: str = "fake-nova"

        async def generate_content_async(self, llm_request: LlmRequest,
                                         stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
            seen["tools"] = sorted((llm_request.tools_dict or {}).keys())
            last = llm_request.contents[-1]
            results = [p.function_response.response for p in last.parts or [] if p.function_response]
            if not results:
                facts = json.loads(last.parts[0].text)
                yield LlmResponse(content=types.Content(role="model", parts=[types.Part(
                    function_call=types.FunctionCall(name="vendor_history", args={
                        "vendor_id": facts["invoice"]["vendor_id"], "exclude_invoice_id": facts["invoice_id"]}))]))
                return
            history = json.loads(results[0]["content"][0]["text"])
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=(
                "Recommendation: review. Line 1 unit price 27.00 is 8% above the PO price 25.00. "
                f"{history['vendor_id']} had the same price problem on "
                f"{history['frequent_discrepancies']['unit_price_mismatch']} earlier invoices."))]))

    mcp_port, a2a_port = free_port(), free_port()
    assert sidecars.start("mcp-test", build_mcp_app(), mcp_port, host="127.0.0.1")
    agent = build_agent(model=FakeReporterModel(), mcp_url=f"http://127.0.0.1:{mcp_port}/mcp")
    assert sidecars.start("a2a-test", build_a2a_app(agent, host="127.0.0.1", port=a2a_port), a2a_port,
                          host="127.0.0.1")
    yield {"mcp": f"http://127.0.0.1:{mcp_port}/mcp", "a2a": f"http://127.0.0.1:{a2a_port}", "seen": seen}
    sidecars.stop_all()


def _mcp(url, method, params=None):
    response = httpx.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
                          headers={"accept": "application/json, text/event-stream"}, timeout=10)
    response.raise_for_status()
    return response.json()["result"]


def test_mcp_server_publishes_and_runs_tools(servers):
    tools = {t["name"]: t for t in _mcp(servers["mcp"], "tools/list")["tools"]}
    assert set(SPEC_TOOLS) | {"vendor_history", "invoice_report", "erp_lookup"} == set(tools)
    assert tools["chunk_ranker"]["annotations"]["readOnlyHint"] is True
    assert tools["vector_indexer"]["annotations"]["readOnlyHint"] is False
    result = _mcp(servers["mcp"], "tools/call", {"name": "chunk_ranker", "arguments": {
        "question": "why flagged", "top_k": 1,
        "candidates": [{"chunk_text": "invoice text", "score": 0.9, "source_type": "invoice"},
                       {"chunk_text": "flagged: price mismatch", "score": 0.8, "source_type": "report"}]}})
    ranked = result["structuredContent"]["result"]
    assert [c["source_type"] for c in ranked] == ["report"]  # the report chunk wins a "why" question


def test_agent_card_describes_the_adk_reporter(servers):
    card = a2a_client.agent_card(servers["a2a"])
    assert card["name"] == "insight_reporter" and "summary" in card["description"]


def test_langgraph_reporter_gets_the_summary_from_adk_over_a2a(servers):
    summary = a2a_client.request_summary(FACTS, url=servers["a2a"])
    assert summary.startswith("Recommendation: review.") and "VEND-004 had the same price problem on 2" in summary
    # The ADK agent discovered its tools on the MCP server (only the allow-listed three) and used one.
    assert servers["seen"]["tools"] == ["erp_lookup", "invoice_report", "vendor_history"]
    assert servers["seen"]["history_args"] == ("VEND-004", FACTS["invoice_id"])


def test_selfcheck_reports_mcp_a2a_and_guardrails(servers, monkeypatch):
    import selfcheck

    settings = get_settings()
    monkeypatch.setattr(settings, "mcp_url", servers["mcp"])
    monkeypatch.setattr(settings, "a2a_reporter_url", servers["a2a"])
    monkeypatch.setattr(selfcheck, "latest_vendor", lambda: "VEND-004")
    monkeypatch.setattr(selfcheck, "results", [])
    selfcheck.check_mcp()
    selfcheck.check_a2a(quick=False)
    selfcheck.check_guardrails()
    lines = {part: (status, detail) for status, part, detail in selfcheck.results}
    assert lines["MCP server"][0] == "PASS" and "14 tools" in lines["MCP server"][1]
    assert lines["MCP tool call"] == ("PASS", "tools/call vendor_history(VEND-004): 2 audited invoice(s), "
                                              "outcomes {'review': 2}")
    assert lines["A2A agent card"][0] == "PASS" and "insight_reporter" in lines["A2A agent card"][1]
    assert lines["A2A + ADK agent"][0] == "PASS" and "passed the guardrail" in lines["A2A + ADK agent"][1]
    assert lines["Guardrails"][0] == "PASS"


def test_selfcheck_names_a_missing_server_and_shortens_errors(monkeypatch):
    import selfcheck

    monkeypatch.setattr(get_settings(), "mcp_url", f"http://127.0.0.1:{free_port()}/mcp")
    monkeypatch.setattr(selfcheck, "results", [])
    selfcheck.check_mcp()
    assert selfcheck.results[0][0] == "FAIL" and "no MCP server answering" in selfcheck.results[0][2]
    bedrock = RuntimeError('litellm.PermissionDeniedError: BedrockException - {"message": "You don\'t have '
                           'access to the model with the specified model ID."}')
    assert selfcheck.short_error(bedrock) == "You don't have access to the model with the specified model ID."


def test_each_a2a_call_is_logged(servers, caplog):
    import logging

    with caplog.at_level(logging.INFO):
        assert a2a_client.request_summary(FACTS, url=servers["a2a"])
    messages = [r.getMessage() for r in caplog.records]
    assert any("A2A message/send -> insight_reporter" in m and " ok in " in m for m in messages)
    assert any("ADK insight_reporter -> MCP tools/call vendor_history" in m and "VEND-004" in m for m in messages)


def test_a2a_failure_returns_none_quickly():
    assert a2a_client.request_summary(FACTS, url=f"http://127.0.0.1:{free_port()}") is None


def test_report_summary_falls_back_when_a_summary_contradicts_the_decision(monkeypatch):
    from nodes import report

    monkeypatch.setattr(audit_repo, "record_guardrail_event", lambda *a, **k: None)
    data = {**FACTS, "discrepancies": [{**FACTS["discrepancies"][0], "message": "price 27.00 vs 25.00"}]}
    monkeypatch.setattr(report.a2a_client, "request_summary", lambda facts: "The invoice is approved for payment.")
    monkeypatch.setattr(report, "_llm_summary", lambda facts: "Recommendation: review. Price is 8% above the PO.")
    assert report.write_summary(data, "i") == ("Recommendation: review. Price is 8% above the PO.", "llm")

    monkeypatch.setattr(report, "_llm_summary", lambda facts: "")
    text, source = report.write_summary(data, "i")
    assert source == "template" and "Recommendation: review" in text

    monkeypatch.setattr(report.a2a_client, "request_summary", lambda facts: "Recommendation: review. Price +8%.")
    assert report.write_summary(data, "i") == ("Recommendation: review. Price +8%.", "adk-a2a")
