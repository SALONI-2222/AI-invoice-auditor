"""Wire-level tests: the real ADK agent, LiteLLM, MCP, A2A and Langfuse SDK, talking real HTTP to
stand-ins for AWS Bedrock (Converse / InvokeModel API) and Langfuse (OpenTelemetry endpoint).

Nothing in the agent is faked except the audit-trail lookup behind the Vendor History tool. The model
calls go out SigV4-signed exactly as they would to Bedrock; LiteLLM is pointed at the stand-in with
AWS_BEDROCK_RUNTIME_ENDPOINT, the same switch AWS uses for VPC endpoints.
"""
import gzip
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from config.settings import get_settings
from database import audit_repo
from services import a2a_client, cache, llm, observability, sidecars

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


def serve(handler) -> int:
    port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return port


def converse(content, stop="end_turn"):
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
            "usage": {"inputTokens": 40, "outputTokens": 12, "totalTokens": 52}, "metrics": {"latencyMs": 2}}


@pytest.fixture
def bedrock(monkeypatch):
    """A stand-in for bedrock-runtime: answers Converse for Nova Lite, refuses Cohere with 403."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
            model = self.path.split("/model/")[-1].rsplit("/", 1)[0]
            call = {"model": model, "signed": self.headers.get("authorization", "").startswith("AWS4-HMAC-SHA256"),
                    "tools": sorted(t["toolSpec"]["name"] for t in body.get("toolConfig", {}).get("tools", [])),
                    "inference": body.get("inferenceConfig"), "extra": body.get("additionalModelRequestFields")}
            calls.append(call)
            if "cohere" in model:
                status, out = 403, {"message": "You don't have access to the model with the specified model ID."}
            else:
                status = 200
                last = body["messages"][-1]["content"]
                results = [c["toolResult"] for c in last if "toolResult" in c]
                if call["tools"] and not results:
                    call["kind"] = "tool_use"
                    out = converse([{"toolUse": {"toolUseId": "t1", "name": "vendor_history",
                                                 "input": {"vendor_id": "VEND-004",
                                                           "exclude_invoice_id": FACTS["invoice_id"]}}}], "tool_use")
                elif results:
                    call["kind"] = "summary"
                    raw = results[0]["content"][0]
                    history = raw.get("json") or json.loads(raw["text"])
                    if "content" in history:
                        history = json.loads(history["content"][0]["text"])
                    out = converse([{"text": f"Recommendation: review. Unit price 27.00 is 8% above 25.00. "
                                              f"{history['vendor_id']} had this on "
                                              f"{history['frequent_discrepancies']['unit_price_mismatch']} "
                                              f"earlier invoices."}])
                else:
                    call["kind"] = "text"
                    out = converse([{"text": "Nova reply. Card 4111 1111 1111 1111 on file."}])
            data = json.dumps(out).encode()
            self.send_response(status)
            if status == 403:
                self.send_header("x-amzn-ErrorType", "AccessDeniedException")
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    port = serve(Handler)
    monkeypatch.setenv("AWS_BEDROCK_RUNTIME_ENDPOINT", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKEFAKEFAKEFAKE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    cache.set_client(SimpleNamespace(get=lambda k: None, set=lambda *a, **k: None, ping=lambda: True))
    llm.UNAVAILABLE_MODELS.clear()
    yield calls
    cache.set_client(None)
    llm.UNAVAILABLE_MODELS.clear()


@pytest.fixture
def langfuse():
    """A stand-in for Langfuse's OpenTelemetry endpoint; the real Langfuse SDK exports to it."""
    from langfuse import Langfuse
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    spans = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length", 0)))
            if self.path.startswith("/api/public/otel/v1/traces"):
                if self.headers.get("content-encoding") == "gzip":
                    raw = gzip.decompress(raw)
                req = ExportTraceServiceRequest()
                req.ParseFromString(raw)
                for rs in req.resource_spans:
                    for ss in rs.scope_spans:
                        for sp in ss.spans:
                            spans.append({"name": sp.name, "trace": sp.trace_id.hex(), "id": sp.span_id.hex(),
                                          "parent": sp.parent_span_id.hex(),
                                          "attrs": {a.key: a.value.string_value for a in sp.attributes}})
            self.send_response(200)
            self.send_header("content-length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST

    port = serve(Handler)
    # The SDK keeps one client per public key: a fresh key per test, so each exports to its own stand-in.
    client = Langfuse(public_key=f"pk-lf-test-{port}", secret_key="sk-lf-test", host=f"http://127.0.0.1:{port}",
                      mask=observability._mask)
    observability.set_client(client)
    yield spans
    observability.set_client(None)
    client.shutdown()


@pytest.fixture
def reporter(bedrock, monkeypatch):
    """The real MCP server and the real ADK Insight Reporter (LiteLlm -> Bedrock) on free ports."""
    from adk_agents.reporter import build_a2a_app, build_agent
    from tools.mcp_server import build_mcp_app

    monkeypatch.setattr(audit_repo, "vendor_history", lambda vendor_id, exclude_invoice_id=None: {
        "vendor_id": vendor_id, "other_invoices": 2, "outcomes": {"review": 2},
        "frequent_discrepancies": {"unit_price_mismatch": 2}})
    monkeypatch.setattr(audit_repo, "record_guardrail_event", lambda *a, **k: None)
    mcp_port, a2a_port = free_port(), free_port()
    assert sidecars.start("mcp-wire", build_mcp_app(), mcp_port, host="127.0.0.1")
    agent = build_agent(mcp_url=f"http://127.0.0.1:{mcp_port}/mcp")  # default model: LiteLlm(REASONING_MODEL)
    assert sidecars.start("a2a-wire", build_a2a_app(agent, host="127.0.0.1", port=a2a_port), a2a_port,
                          host="127.0.0.1")
    yield f"http://127.0.0.1:{a2a_port}"
    sidecars.stop_all()


def test_adk_agent_calls_bedrock_with_mcp_tools_over_a2a(reporter, bedrock):
    summary = a2a_client.request_summary(FACTS, url=reporter)
    assert summary == ("Recommendation: review. Unit price 27.00 is 8% above 25.00. "
                       "VEND-004 had this on 2 earlier invoices.")
    adk_calls = [c for c in bedrock if c["tools"]]
    assert [c["kind"] for c in adk_calls] == ["tool_use", "summary"]  # model asked for the tool, then answered
    assert adk_calls[0]["tools"] == ["erp_lookup", "invoice_report", "vendor_history"]  # discovered over MCP
    # AWS's Nova tool-use guide: greedy decoding and room for the <thinking> Nova writes before a tool call.
    for c in adk_calls:
        assert c["inference"]["temperature"] == 0 and c["inference"]["maxTokens"] == 3000
        assert c["extra"] == {"inferenceConfig": {"topK": 1}} and isinstance(c["extra"]["inferenceConfig"]["topK"], int)
    assert all(c["signed"] and c["model"].startswith("amazon.nova-lite") for c in adk_calls)


def test_task_model_without_access_falls_back_on_the_wire(bedrock):
    text = llm.complete("bedrock/cohere.command-r-plus-v1:0", [{"role": "user", "content": "Translate: Hallo"}])
    assert text.startswith("Nova reply")
    assert bedrock[0]["model"].startswith("cohere") and bedrock[-1]["model"].startswith("amazon.nova-lite")
    assert "bedrock/cohere.command-r-plus-v1:0" in llm.UNAVAILABLE_MODELS


def test_traces_reach_langfuse_masked(reporter, bedrock, langfuse):
    from tools.rag_tools import response_synthesizer

    with observability.observe("rag.ask", as_type="agent", input="card 4111 1111 1111 1111"):
        response_synthesizer("What is on file?", "[1] context")
    assert a2a_client.request_summary(FACTS, url=reporter)
    observability.flush()
    names = {s["name"] for s in langfuse}
    assert {"rag.ask", "tool: response_synthesizer", f"llm: {get_settings().rag_model}",
            "a2a: insight_reporter"} <= names
    assert any(n.startswith("tools/call vendor_history") or n == "execute_tool vendor_history" for n in names)
    exported = json.dumps([s["attrs"] for s in langfuse])
    assert "4111 1111 1111 1111" not in exported and "[card ending 1111]" in exported


def test_a_tool_called_over_mcp_stays_in_the_agents_trace(bedrock, langfuse, monkeypatch):
    """The LangGraph agent's "mcp: tools/call X" span and the tool's own span in the MCP server share one
    trace: the trace context travels with the MCP request (traceparent header)."""
    from rag.nodes.generate import generate_node
    from services import mcp_client
    from tools.mcp_server import build_mcp_app

    settings = get_settings()
    port = free_port()
    assert sidecars.start("mcp-trace", build_mcp_app(), port, host="127.0.0.1")
    monkeypatch.setattr(settings, "tools_via_mcp", True)
    monkeypatch.setattr(settings, "mcp_local_fallback", False)
    monkeypatch.setattr(settings, "mcp_url", f"http://127.0.0.1:{port}/mcp")
    mcp_client.reset()
    try:
        with observability.observe("rag.ask", as_type="agent", input="Why?"):
            assert generate_node({"question": "Why?", "context": "[1] price mismatch"})["answer"]
        observability.flush()
    finally:
        sidecars.stop_all()
        mcp_client.reset()
    by_name = {s["name"]: s for s in langfuse}
    root, call, tool = by_name["rag.ask"], by_name["mcp: tools/call response_synthesizer"], \
        by_name["tool: response_synthesizer"]
    assert root["trace"] == call["trace"] == tool["trace"]
    agent = next(s for s in langfuse if s["id"] == call["parent"])   # the Generation agent's own span
    assert agent["parent"] == root["id"] and agent["attrs"].get("langfuse.observation.type") == "agent"
    assert tool["parent"] == call["id"]
    assert by_name[f"llm: {settings.rag_model}"]["parent"] == tool["id"]  # the model call ran inside the tool
