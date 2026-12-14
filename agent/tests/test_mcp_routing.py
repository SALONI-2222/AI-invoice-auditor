"""Every agent tool call goes through the MCP server (TOOLS_VIA_MCP=true, the production default).

A real MCP server runs on a free local port; the tools' module-level functions (what the LangGraph nodes
call) send tools/call to it. The results must equal an in-process run, the error types must survive the
round trip, and the client must count every call.
"""
import shutil
import socket
from pathlib import Path

import pytest

from config.settings import get_settings
from services import erp_client, mcp_client, sidecars
from tools import invoice_tools, rag_tools
from tools.registry import REGISTRY, ToolGuardrailError, load_all

SAMPLES = Path(__file__).parent / "sample_invoices"
INVOICE = {"invoice_no": "INV-1001", "invoice_date": "2026-03-01", "vendor_id": "VEND-001", "currency": "USD",
           "po_number": "PO-1001", "subtotal": "600.00", "tax_amount": "60.00", "total_amount": "660.00"}
LINES = [{"line_number": 1, "item_code": "SKU-001", "description": "Pallet Wrap Roll", "qty": "50",
          "unit_price": "12.00", "total": "600.00"}]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def routed(monkeypatch, tmp_path):
    """A real MCP server, and tool routing switched on (as in production)."""
    from tools.mcp_server import build_mcp_app

    settings = get_settings()
    port = free_port()
    assert sidecars.start("mcp-routing", build_mcp_app(), port, host="127.0.0.1")
    monkeypatch.setattr(settings, "tools_via_mcp", True)
    monkeypatch.setattr(settings, "mcp_enabled", True)
    monkeypatch.setattr(settings, "mcp_local_fallback", False)
    monkeypatch.setattr(settings, "mcp_url", f"http://127.0.0.1:{port}/mcp")
    monkeypatch.setattr(settings, "incoming_dir", str(tmp_path))
    mcp_client.reset()
    yield mcp_client.get_client()
    sidecars.stop_all()
    mcp_client.reset()


def test_the_agents_discover_every_tool_over_mcp(routed):
    tools = routed.discover()
    load_all()
    assert set(tools) == set(REGISTRY) and len(tools) == 14
    assert routed.server_info["name"] == "invoice-auditor-tools"
    assert tools["data_harvester"]["inputSchema"]["required"] == ["file_path", "file_type"]


def test_pipeline_tools_run_over_mcp_with_the_same_results(routed, erp):
    issues = invoice_tools.data_validator(INVOICE, LINES)
    assert issues == invoice_tools.data_validator.run_here(INVOICE, LINES)
    erp_ctx = {"po_number": "PO-1001", "po": invoice_tools.erp_lookup("po", "PO-1001"),
               "vendor_id": "VEND-001", "vendor_id_from_po": None,
               "vendor": invoice_tools.erp_lookup("vendor", "VEND-001"),
               "skus": {"SKU-001": invoice_tools.erp_lookup("sku", "SKU-001")}, "fetched": {}, "unavailable": None}
    assert erp_ctx["po"] == erp_client.get_purchase_order("PO-1001")
    business = invoice_tools.business_validator(INVOICE, LINES, erp_ctx)
    assert business == invoice_tools.business_validator.run_here(INVOICE, LINES, erp_ctx)
    report = invoice_tools.insight_reporter(issues + business, 0.99)
    assert report == invoice_tools.insight_reporter.run_here(issues + business, 0.99)
    ranked = rag_tools.chunk_ranker("why flagged", [{"chunk_text": "price mismatch", "score": 0.8,
                                                     "source_type": "report"}], top_k=1)
    assert ranked[0]["source_type"] == "report"
    assert routed.calls == {"data_validator": 1, "erp_lookup": 3, "business_validator": 1,
                            "insight_reporter": 1, "chunk_ranker": 1}


def test_file_tools_run_over_mcp(routed, tmp_path):
    invoice = tmp_path / "INV_ES_002.docx"
    shutil.copy(SAMPLES / "INV_ES_002.docx", invoice)
    seen = invoice_tools.invoice_watcher(str(invoice))
    assert seen["file_type"] == "docx" and len(seen["checksum"]) == 64
    harvested = invoice_tools.data_harvester(str(invoice), "docx")
    assert harvested == invoice_tools.data_harvester.run_here(str(invoice), "docx")
    assert routed.calls == {"invoice_watcher": 1, "data_harvester": 1}


def test_a_guardrail_refusal_comes_back_as_the_same_error(routed):
    with pytest.raises(ToolGuardrailError, match="outside the incoming folder"):
        invoice_tools.invoice_watcher("/etc/passwd")
    with pytest.raises(ToolGuardrailError, match="not an invoice id"):
        rag_tools.vector_indexer("../../etc")
    assert routed.errors == {"invoice_watcher": 1, "vector_indexer": 1}


def test_a_model_failure_comes_back_as_llm_error(routed, monkeypatch):
    from services.llm import LLMError

    def judge_down(*_, **__):
        raise LLMError("bedrock unreachable")

    monkeypatch.setattr(rag_tools, "complete_json", judge_down)
    with pytest.raises(LLMError, match="bedrock unreachable"):
        rag_tools.rag_evaluator("q", "ctx", "answer")


def test_erp_fetch_step_uses_the_erp_lookup_tool_over_mcp(routed, erp, monkeypatch):
    from nodes.fetch_erp import lookup
    from services.erp_fetcher import fetch_erp_context

    ctx = fetch_erp_context({"po_number": "PO-1001"}, LINES, lookup=lookup)
    assert ctx["vendor_id_from_po"] == "VEND-001" and ctx["skus"]["SKU-001"]["item_code"] == "SKU-001"
    assert routed.calls["erp_lookup"] == 3  # PO, vendor (taken from the PO), SKU
    assert lookup("po", "not an id!") is None  # refused by the tool's guardrail = cannot exist in the ERP

    def erp_down(_):
        raise erp_client.ErpUnavailable("GET /po/PO-1001 failed: connection refused")

    monkeypatch.setattr(erp_client, "get_purchase_order", erp_down)
    ctx = fetch_erp_context({"po_number": "PO-1001"}, LINES, lookup=lookup)  # ErpUnavailable crossed MCP
    assert "connection refused" in ctx["unavailable"]


def test_rag_generation_agent_calls_its_tool_over_mcp(routed, monkeypatch):
    from rag.nodes.generate import generate_node

    monkeypatch.setattr(rag_tools, "complete", lambda *a, **k: "PO-1001 has a price mismatch [1].")
    out = generate_node({"question": "Why?", "context": "[1] price mismatch", "attempt": 0})
    assert out["answer"] == "PO-1001 has a price mismatch [1]."
    assert routed.calls == {"response_synthesizer": 1}


def test_mcp_down_runs_the_tool_in_process_and_counts_it(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "tools_via_mcp", True)
    monkeypatch.setattr(settings, "mcp_url", f"http://127.0.0.1:{free_port()}/mcp")  # nothing listening
    monkeypatch.setattr(settings, "mcp_local_fallback", True)
    mcp_client.reset()
    ranked = rag_tools.chunk_ranker("q", [{"chunk_text": "a", "score": 0.5, "source_type": "invoice"}])
    assert ranked and mcp_client.stats()["local_fallbacks"] == 1
    monkeypatch.setattr(settings, "mcp_local_fallback", False)
    with pytest.raises(mcp_client.McpUnavailable):
        rag_tools.chunk_ranker("q", [])
    mcp_client.reset()


def test_every_mcp_call_is_logged(routed, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="services.mcp_client"):
        rag_tools.chunk_ranker("q", [{"chunk_text": "a", "score": 0.5, "source_type": "invoice"}])
    assert any("MCP tools/call chunk_ranker -> ok" in r.getMessage() for r in caplog.records)
