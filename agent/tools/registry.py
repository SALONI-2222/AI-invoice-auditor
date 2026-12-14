"""The tool registry: every tool the agents use, declared once, and every call routed over MCP.

A tool is a plain Python function with a name and a description taken from the spec
(Invoice-Watcher Tool, Data Harvester Tool, ...). The `@agent_tool` decorator:

  1. registers it here, so the MCP server (tools/mcp_server.py) publishes it: all 14 tools are on MCP,
  2. turns the module-level function into an MCP proxy: when an agent calls `data_harvester(path, "pdf")`
     and TOOLS_VIA_MCP=true (the default), the call is sent to the MCP server as
     tools/call {"name": "data_harvester", "arguments": {...}} (services/mcp_client.py), the tool runs
     there, and its result (or its error, raised again as the same exception type) comes back,
  3. wraps the run in a Langfuse "tool" observation, nested under the calling agent's
     "mcp: tools/call ..." span (the trace context travels with the MCP request),
  4. applies the tool guardrails: argument size limits, and for file tools a path check that only
     allows files inside the incoming folder (no path traversal).

So the LangGraph agents (agent/nodes, agent/rag/nodes) and the Google ADK agent (agent/adk_agents)
discover and invoke their tools the same way: over the Model Context Protocol. With
TOOLS_VIA_MCP=false (the unit tests) the proxy runs the tool in-process instead. If the MCP server is
unreachable and MCP_LOCAL_FALLBACK=true, the tool runs in-process too, with a warning and a counter
(GET /integrations, selfcheck.py), so an audit never stops.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from config.settings import get_settings
from services import observability

log = logging.getLogger(__name__)
MAX_ARG_CHARS = 200_000


@dataclass(frozen=True)
class ToolSpec:
    name: str              # machine name, e.g. "data_harvester"
    title: str             # name from the spec, e.g. "Data Harvester Tool"
    description: str
    agent: str             # which agent uses it
    framework: str         # "LangGraph (via MCP)" or "Google ADK (via MCP)"
    mcp: bool              # published on the MCP server (all tools are)
    read_only: bool
    uses_llm: bool
    fn: Callable[..., Any]


REGISTRY: dict[str, ToolSpec] = {}


class ToolGuardrailError(ValueError):
    """A tool call was refused by a tool guardrail."""


def _check_args(name: str, args: tuple, kwargs: dict) -> None:
    for value in list(args) + list(kwargs.values()):
        if isinstance(value, str) and len(value) > MAX_ARG_CHARS:
            raise ToolGuardrailError(f"{name}: argument longer than {MAX_ARG_CHARS} characters")


def require_incoming_path(path: str) -> Path:
    """File tools may only read files inside the incoming folder (the mounted volume)."""
    incoming = Path(get_settings().incoming_dir).resolve()
    resolved = Path(path).resolve()
    if resolved != incoming and incoming not in resolved.parents:
        raise ToolGuardrailError(f"refused to read {path}: outside the incoming folder")
    return resolved


_SERVER_SIDE: contextvars.ContextVar[bool] = contextvars.ContextVar("tool_runs_in_mcp_server", default=False)
_warned: set[str] = set()


@contextlib.contextmanager
def server_side():
    """Set by the MCP server while it runs a tool: calls made there run in-process (no loop back)."""
    token = _SERVER_SIDE.set(True)
    try:
        yield
    finally:
        _SERVER_SIDE.reset(token)


def routes_over_mcp() -> bool:
    settings = get_settings()
    return settings.tools_via_mcp and settings.mcp_enabled and not _SERVER_SIDE.get()


def _error_types() -> dict[str, type[BaseException]]:
    from services.erp_client import ErpUnavailable
    from services.llm import LLMError

    return {"ToolGuardrailError": ToolGuardrailError, "LLMError": LLMError, "ErpUnavailable": ErpUnavailable,
            "ValueError": ValueError, "KeyError": KeyError, "TypeError": TypeError, "LookupError": LookupError,
            "FileNotFoundError": FileNotFoundError, "RuntimeError": RuntimeError}


def _call_over_mcp(spec: ToolSpec, signature: inspect.Signature, args: tuple, kwargs: dict) -> Any:
    from services import mcp_client

    arguments = json.loads(json.dumps(dict(signature.bind(*args, **kwargs).arguments), default=str))
    settings = get_settings()
    with observability.observe(f"mcp: tools/call {spec.name}", as_type="tool",
                               input={k: observability.shorten(v, 300) for k, v in arguments.items()},
                               metadata={"protocol": "mcp", "server": settings.mcp_url, "title": spec.title,
                                         "agent": spec.agent}) as obs:
        try:
            result = mcp_client.get_client().call_tool(spec.name, arguments, headers=observability.trace_headers())
        except mcp_client.McpToolError as exc:
            error_type = _error_types().get(exc.error_type)
            if error_type is None:
                raise
            raise error_type(str(exc)) from exc
        except mcp_client.McpUnavailable as exc:
            if not settings.mcp_local_fallback:
                raise
            mcp_client.FALLBACKS[spec.name] += 1
            (log.warning if spec.name not in _warned else log.debug)(
                "MCP unavailable (%s); running %s in-process", exc, spec.name)
            _warned.add(spec.name)
            observability.update(obs, level="WARNING", status_message=f"MCP unavailable, ran in-process: {exc}"[:300])
            return spec.fn(*args, **kwargs)
        observability.update(obs, output=observability._summarise(result))
        return result


def agent_tool(name: str, title: str, description: str, *, agent: str, mcp: bool = True,
               read_only: bool = True, uses_llm: bool = False, framework: str = "LangGraph (via MCP)") -> Callable:
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def run_here(*args: Any, **kwargs: Any) -> Any:
            """The tool itself, with guardrails and a Langfuse span: what the MCP server executes."""
            _check_args(name, args, kwargs)
            if not observability.enabled():
                return fn(*args, **kwargs)
            with observability.observe(f"tool: {name}", as_type="tool",
                                       input={"args": [observability.shorten(a, 300) for a in args],
                                              "kwargs": {k: observability.shorten(v, 300) for k, v in kwargs.items()}},
                                       metadata={"title": title, "agent": agent}) as obs:
                result = fn(*args, **kwargs)
                observability.update(obs, output=observability._summarise(result))
                return result

        run_here.__signature__ = signature  # the MCP server builds the input schema from it
        spec = ToolSpec(name, title, description, agent, framework, mcp, read_only, uses_llm, run_here)
        REGISTRY[name] = spec

        @functools.wraps(fn)
        def tool(*args: Any, **kwargs: Any) -> Any:
            """What the agents call: tools/call over MCP, or the tool in-process when routing is off."""
            if spec.mcp and routes_over_mcp():
                _check_args(name, args, kwargs)
                return _call_over_mcp(spec, signature, args, kwargs)
            return run_here(*args, **kwargs)

        tool.__signature__ = signature
        tool.spec = spec          # type: ignore[attr-defined]
        tool.run_here = run_here  # type: ignore[attr-defined]
        return tool

    return decorator


def load_all() -> dict[str, ToolSpec]:
    """Import every tool module so the registry is complete."""
    from tools import invoice_tools, rag_tools  # noqa: F401  (registration happens on import)

    return REGISTRY


def catalog() -> list[dict[str, Any]]:
    """What the System page and docs show: every tool, who uses it and whether it is on MCP."""
    load_all()
    return [{"name": s.name, "title": s.title, "agent": s.agent, "framework": s.framework, "mcp": s.mcp,
             "read_only": s.read_only, "uses_llm": s.uses_llm, "description": s.description}
            for s in REGISTRY.values()]
