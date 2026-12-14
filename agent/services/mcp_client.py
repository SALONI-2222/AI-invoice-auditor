"""MCP client of the LangGraph agents: every tool call goes through the MCP server.

The pipeline agents (monitor, extractor, translation, validation, reporting, indexing) and the RAG agents
(retrieval, augmentation, generation, reflection) do not call their tool functions directly. When
TOOLS_VIA_MCP=true (the default) each call goes through the MCP server at MCP_URL (tools/mcp_server.py),
with the same protocol the Google ADK agent uses:

  1. discover   initialize, then tools/list (once, cached; listed again if a tool is missing)
  2. invoke     tools/call {name, arguments}  over streamable HTTP (JSON-RPC 2.0)
  3. result     structuredContent (or the text content), turned back into the Python value
  4. errors     a tool error comes back as isError with "[ErrorType] message"; tools/registry.py
                raises the same exception type again, so the agents handle it as before

The client is synchronous (the LangGraph nodes run in plain threads) and keeps one HTTP connection
pool. It counts every call, so /integrations and selfcheck.py can show that the tools really ran
over MCP, and logs one line per call (MCP_LOG_CALLS=true):
    INFO [services.mcp_client] MCP tools/call data_harvester -> ok in 0.21 s
"""
from __future__ import annotations

import itertools
import json
import logging
import re
import threading
import time
from collections import Counter
from typing import Any

import httpx

from config.settings import get_settings

log = logging.getLogger(__name__)
CLIENT_INFO = {"name": "invoice-auditor-langgraph-agents", "version": "1.1"}
ERROR_TAG = re.compile(r"\[(?P<type>[A-Za-z_][A-Za-z0-9_]*)\] (?P<message>.*)", re.DOTALL)


class McpUnavailable(RuntimeError):
    """The MCP server could not be reached, or does not offer the tool."""


class McpToolError(RuntimeError):
    """The tool ran on the MCP server and failed. `error_type` is the exception class it raised there."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type


class McpClient:
    def __init__(self, url: str, timeout: float) -> None:
        self.url = url
        self._http = httpx.Client(timeout=httpx.Timeout(timeout, connect=5.0),
                                  headers={"accept": "application/json, text/event-stream"})
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._tools: dict[str, dict[str, Any]] | None = None
        self._protocol: str | None = None
        self.server_info: dict[str, Any] = {}
        self.calls: Counter[str] = Counter()      # tools/call per tool
        self.errors: Counter[str] = Counter()     # tool errors per tool

    # ------------------------------------------------------------------ JSON-RPC over streamable HTTP
    def _post(self, method: str, params: dict[str, Any] | None = None, *, notify: bool = False,
              headers: dict[str, str] | None = None) -> Any:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        if not notify:
            payload["id"] = next(self._ids)
        extra = dict(headers or {})
        if self._protocol:
            extra["mcp-protocol-version"] = self._protocol
        try:
            response = self._http.post(self.url, json=payload, headers=extra)
        except httpx.TransportError as exc:
            raise McpUnavailable(f"MCP server unreachable at {self.url}: {exc}") from exc
        if notify:
            return None
        if response.status_code >= 400:
            raise McpUnavailable(f"MCP server answered HTTP {response.status_code} to {method}: "
                                 f"{response.text[:200]}")
        body = _json_body(response)
        if "error" in body:
            error = body["error"]
            raise McpUnavailable(f"MCP error {error.get('code')} on {method}: {error.get('message')}")
        return body.get("result")

    # ------------------------------------------------------------------ discovery
    def discover(self, refresh: bool = False) -> dict[str, dict[str, Any]]:
        """initialize + tools/list. Returns {tool name: tool definition} (name, description, schemas)."""
        with self._lock:
            if self._tools is not None and not refresh:
                return self._tools
            from mcp.types import LATEST_PROTOCOL_VERSION

            self._protocol = None
            init = self._post("initialize", {"protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {},
                                             "clientInfo": CLIENT_INFO}) or {}
            self._protocol = init.get("protocolVersion") or LATEST_PROTOCOL_VERSION
            self.server_info = init.get("serverInfo") or {}
            self._post("notifications/initialized", notify=True)
            tools: dict[str, dict[str, Any]] = {}
            cursor = None
            while True:
                page = self._post("tools/list", {"cursor": cursor} if cursor else {}) or {}
                for tool in page.get("tools", []):
                    tools[tool["name"]] = tool
                cursor = page.get("nextCursor")
                if not cursor:
                    break
            self._tools = tools
            log.info("MCP tools discovered at %s: %s", self.url, ", ".join(sorted(tools)))
            return tools

    # ------------------------------------------------------------------ invocation
    def call_tool(self, name: str, arguments: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
        tools = self.discover()
        if name not in tools:
            tools = self.discover(refresh=True)
            if name not in tools:
                raise McpUnavailable(f"the MCP server at {self.url} does not offer the tool {name!r}")
        started = time.monotonic()
        result = self._post("tools/call", {"name": name, "arguments": arguments}, headers=headers) or {}
        self.calls[name] += 1
        if get_settings().mcp_log_calls:
            log.info("MCP tools/call %s -> %s in %.2f s", name, "error" if result.get("isError") else "ok",
                     time.monotonic() - started)
        if result.get("isError"):
            self.errors[name] += 1
            text = _text(result)
            match = ERROR_TAG.search(text)
            if match:
                raise McpToolError(match["type"], match["message"])
            raise McpToolError("McpToolError", text)
        return _value(tools[name], result)

    def stats(self) -> dict[str, Any]:
        return {"url": self.url, "server": self.server_info.get("name"),
                "discovered": sorted(self._tools or {}), "calls": sum(self.calls.values()),
                "errors": sum(self.errors.values()), "calls_by_tool": dict(sorted(self.calls.items()))}

    def close(self) -> None:
        self._http.close()


def _json_body(response: httpx.Response) -> dict[str, Any]:
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        data = [line[5:].strip() for line in response.text.splitlines() if line.startswith("data:")]
        return json.loads(data[-1]) if data else {}
    return response.json()


def _text(result: dict[str, Any]) -> str:
    return "\n".join(c.get("text", "") for c in result.get("content") or [] if c.get("type") == "text")


def _value(tool: dict[str, Any], result: dict[str, Any]) -> Any:
    """The Python value the tool returned. MCP wraps non-object results as {"result": ...}."""
    if "structuredContent" in result and result["structuredContent"] is not None:
        structured = result["structuredContent"]
        props = (tool.get("outputSchema") or {}).get("properties") or {}
        if isinstance(structured, dict) and set(props) == {"result"} and set(structured) <= {"result"}:
            return structured.get("result")
        return structured
    text = _text(result)
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


# ---------------------------------------------------------------------- one shared client + counters
_client: McpClient | None = None
_client_lock = threading.Lock()
FALLBACKS: Counter[str] = Counter()   # tool calls that ran in-process because MCP was unavailable


def get_client() -> McpClient:
    global _client
    settings = get_settings()
    with _client_lock:
        if _client is None or _client.url != settings.mcp_url:
            _client = McpClient(settings.mcp_url, settings.mcp_tool_timeout_seconds)
        return _client


def reset() -> None:
    """Tests: forget the client (new URL) and the counters."""
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
        _client = None
    FALLBACKS.clear()


def stats() -> dict[str, Any]:
    settings = get_settings()
    base = _client.stats() if _client is not None else {"url": settings.mcp_url, "calls": 0, "errors": 0,
                                                         "calls_by_tool": {}, "discovered": []}
    return {**base, "enabled": settings.tools_via_mcp and settings.mcp_enabled,
            "local_fallbacks": sum(FALLBACKS.values()), "fallbacks_by_tool": dict(sorted(FALLBACKS.items()))}
