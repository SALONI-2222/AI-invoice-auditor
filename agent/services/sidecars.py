"""Runs the agent container's extra servers next to the main API (port 8000):

  port 8002  A2A server  - Google ADK Insight Reporter (adk_agents/reporter.py)
  port 8003  MCP server  - every agent tool (tools/mcp_server.py); listens on MCP_HOST (127.0.0.1)
  port 8004  A2A server  - Google ADK Invoice Assistant (adk_agents/assistant.py)

Each runs uvicorn in its own thread with its own event loop. The MCP server is started first, before
the folder watcher, because every agent calls its tools through it. If a server cannot start, the
agent logs a warning and keeps working: tool calls then run in-process (MCP_LOCAL_FALLBACK, counted),
the Reporting agent writes its own summary, and the invoice page says the assistant is unavailable.
Nothing new is published on the host.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import uvicorn

log = logging.getLogger(__name__)
_servers: dict[str, uvicorn.Server] = {}


def start(name: str, app: Any, port: int, host: str = "0.0.0.0", wait_seconds: float = 10.0) -> bool:
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False))
    thread = threading.Thread(target=server.run, name=f"{name}-server", daemon=True)
    thread.start()
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if server.started:
            _servers[name] = server
            log.info("%s server listening on port %d", name, port)
            return True
        if not thread.is_alive():
            break
        time.sleep(0.05)
    log.warning("%s server did not start on port %d", name, port)
    return False


def running() -> dict[str, bool]:
    return {name: bool(server.started and not server.should_exit) for name, server in _servers.items()}


def stop_all() -> None:
    for server in _servers.values():
        server.should_exit = True
    _servers.clear()


def start_configured() -> dict[str, bool]:
    """Start the MCP server first (the ADK agents discover their tools there), then the A2A servers."""
    from config.settings import get_settings

    settings = get_settings()
    status: dict[str, bool] = {}
    if settings.mcp_enabled:
        try:
            from tools.mcp_server import build_mcp_app

            status["mcp"] = start("mcp", build_mcp_app(), settings.mcp_port, host=settings.mcp_host)
        except Exception as exc:  # noqa: BLE001
            log.warning("MCP server not started: %s", exc)
            status["mcp"] = False
    if settings.a2a_enabled:
        try:
            from adk_agents.reporter import build_a2a_app

            status["a2a"] = start("a2a", build_a2a_app(), settings.a2a_port)
        except Exception as exc:  # noqa: BLE001
            log.warning("A2A Insight Reporter not started: %s", exc)
            status["a2a"] = False
    if settings.a2a_enabled and settings.a2a_assistant_enabled:
        try:
            from adk_agents.assistant import build_a2a_app as build_assistant_app

            status["a2a-assistant"] = start("a2a-assistant", build_assistant_app(), settings.a2a_assistant_port)
        except Exception as exc:  # noqa: BLE001
            log.warning("A2A Invoice Assistant not started: %s", exc)
            status["a2a-assistant"] = False
    return status
