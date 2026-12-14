"""MCP server: publishes every agent tool over the Model Context Protocol, and runs every tool call.

Runs inside the agent container on port 8003 (streamable HTTP, path /mcp), started by app.py before
the folder watcher. All 14 tools of tools/registry.py are published: the 11 tools named in the spec
plus ERP Lookup, Vendor History and Invoice Report. Every agent reaches its tools here:

  LangGraph agents      services/mcp_client.py   initialize, tools/list, tools/call  (via tools/registry.py)
  Google ADK reporter   McpToolset               tools/list, tools/call  (three allow-listed tools)
  Google ADK assistant  McpToolset               tools/list, tools/call  (four allow-listed tools)
  selfcheck.py          raw JSON-RPC             tools/list, tools/call vendor_history

Each tool call:
  - continues the caller's Langfuse trace (traceparent header), so "mcp: tools/call X" on the agent's
    side and "tool: X" here are one trace,
  - runs the tool with its guardrails (file tools only read inside incoming/, ids validated, size limits),
  - returns plain JSON (Decimal -> string) as structured content,
  - reports a failure as isError with "[ErrorType] message", so the calling agent can raise the same
    exception type again (an unexpected crash would otherwise reach the client as a bare
    "Error executing tool X").

The server listens on MCP_HOST (127.0.0.1 by default: only the agent container itself, because the
published tools include file readers and the Qdrant writer). Annotations tell clients which tools are
read-only (readOnlyHint) and which write (Vector-Indexer).

Try it (the agent image has no curl, so the request is sent with Python's httpx):
  docker compose exec agent python -c "import httpx; r = httpx.post('http://127.0.0.1:8003/mcp', \\
    json={'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}, \\
    headers={'accept': 'application/json, text/event-stream'}); print([t['name'] for t in r.json()['result']['tools']])"
or run every check at once: docker compose exec agent python selfcheck.py
"""
from __future__ import annotations

import inspect
import json
from typing import Any, Callable

from services import observability
from tools.registry import REGISTRY, ToolSpec, load_all, server_side

SERVER_NAME = "invoice-auditor-tools"


def _published(spec: ToolSpec) -> Callable[..., Any]:
    """The function the MCP server calls for one tool: same parameters as the tool, plus the request context."""
    from mcp.server.mcpserver import Context
    from mcp.server.mcpserver.exceptions import ToolError

    run_here = spec.fn
    signature = inspect.signature(run_here)

    def tool(*args: Any, ctx: Context | None = None, **kwargs: Any) -> Any:
        headers = ctx.headers if ctx is not None else None
        with observability.attached_trace(headers), server_side():
            try:
                result = run_here(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - every failure goes back to the caller, typed
                raise ToolError(f"[{type(exc).__name__}] {exc}") from exc
        return json.loads(json.dumps(result, default=str))

    params = list(signature.parameters.values())
    params.append(inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Context))
    tool.__signature__ = signature.replace(parameters=params)  # type: ignore[attr-defined]
    tool.__annotations__ = {**run_here.__annotations__, "ctx": Context}
    tool.__wrapped__ = run_here  # type: ignore[attr-defined]  # string annotations resolve in the tool's module
    tool.__name__ = spec.name
    tool.__qualname__ = spec.name
    tool.__doc__ = spec.description
    return tool


def published_tools() -> list[str]:
    load_all()
    return [name for name, spec in REGISTRY.items() if spec.mcp]


def build_mcp_server():
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    load_all()
    server = MCPServer(name=SERVER_NAME, version="1.1",
                       instructions="Tools of the AI Invoice Auditor agents: invoice intake (Invoice-Watcher, "
                                    "Data Harvester), translation (Lang-Bridge), validation (Data Validation, ERP "
                                    "Lookup, Business Validation), reporting (Insight Reporter, Vendor History, "
                                    "Invoice Report) and RAG (Vector-Indexer, Semantic-Retriever, Chunk-Ranker, "
                                    "Response-Synthesizer, RAG-Evaluator). Only the Vector-Indexer writes.")
    for spec in REGISTRY.values():
        if spec.mcp:
            server.add_tool(_published(spec), name=spec.name, title=spec.title, description=spec.description,
                            annotations=ToolAnnotations(title=spec.title, readOnlyHint=spec.read_only,
                                                        destructiveHint=False, idempotentHint=True,
                                                        openWorldHint=spec.uses_llm))
    return server


def build_mcp_app(allowed_hosts: list[str] | None = None):
    """Starlette app for uvicorn. DNS-rebinding protection allows only the names the stack uses."""
    from mcp.server.transport_security import TransportSecuritySettings

    hosts = allowed_hosts or ["localhost:*", "127.0.0.1:*", "agent:*"]
    return build_mcp_server().streamable_http_app(
        stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts,
                                                     allowed_origins=[f"http://{h}" for h in hosts]))
