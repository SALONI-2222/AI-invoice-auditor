"""A2A client: how LangGraph agents and the agent API talk to the Google ADK agents.

  request_summary  LangGraph Reporting agent (nodes/report.py) -> ADK Insight Reporter (:8002):
                   the audit facts go out as an A2A message, the auditor summary comes back.
  ask_assistant    agent API (POST /invoices/{id}/assistant) -> ADK Invoice Assistant (:8004):
                   an auditor's question goes out, the answer and the MCP tools it used come back.

The client first reads the agent card (/.well-known/agent-card.json), so an agent can move to another
container or host by changing A2A_REPORTER_URL or A2A_ASSISTANT_URL only.

The pipeline is synchronous (LangGraph nodes run in the watcher thread); the A2A SDK is async. Each
call runs in its own event loop. Any failure (agent down, timeout, task failed) returns None and
the Reporting agent falls back to its own summary, so A2A can never block an audit.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
import uuid
from typing import Any, Coroutine

import httpx

from config.settings import get_settings
from services import observability

log = logging.getLogger(__name__)
CARD_PATH = "/.well-known/agent-card.json"
THINKING = re.compile(r"<thinking>.*?(</thinking>|$)\s*", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Amazon Nova may put its reasoning in <thinking> tags; the auditor only gets the answer."""
    return THINKING.sub("", text or "").strip()


def run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine from sync code, even if the current thread already has a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=runner, name="a2a-call")
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _parts_text(parts: Any) -> list[str]:
    return [p.text for p in parts or [] if getattr(p, "text", "")]


def _tool_calls(parts: Any) -> list[str]:
    """Names of the tools an ADK agent called: ADK streams each function call as a data part
    {"name": ..., "args": ...} in a working-status message."""
    from google.protobuf.json_format import MessageToDict

    names = []
    for part in parts or []:
        try:
            if part.WhichOneof("content") != "data":
                continue
            data = MessageToDict(part.data)
        except Exception:  # noqa: BLE001  (an unexpected part shape only loses the tool list)
            continue
        if isinstance(data, dict) and isinstance(data.get("name"), str) and "args" in data:
            names.append(data["name"])
    return names


async def _send(url: str, text: str, timeout: float, tool_calls: list[str] | None = None) -> str:
    from a2a.client import ClientConfig, create_client
    from a2a.types import Message, Part, Role, SendMessageRequest, TaskState

    async with httpx.AsyncClient(timeout=timeout) as http:
        client = await create_client(url, client_config=ClientConfig(httpx_client=http),
                                     resolver_http_kwargs={"timeout": timeout})
        try:
            message = Message(role=Role.ROLE_USER, parts=[Part(text=text)], message_id=str(uuid.uuid4()))
            answer: list[str] = []
            async for event in client.send_message(SendMessageRequest(message=message)):
                kind = event.WhichOneof("payload")
                if kind == "artifact_update":
                    answer = _parts_text(event.artifact_update.artifact.parts) or answer
                elif kind == "message":
                    answer = _parts_text(event.message.parts) or answer
                elif kind == "task":
                    for artifact in event.task.artifacts:
                        answer = _parts_text(artifact.parts) or answer
                    if tool_calls is not None:
                        for past in event.task.history:
                            tool_calls.extend(_tool_calls(past.parts))
                elif kind == "status_update":
                    status = event.status_update.status
                    if status.state in (TaskState.TASK_STATE_FAILED, TaskState.TASK_STATE_REJECTED,
                                        TaskState.TASK_STATE_CANCELED):
                        raise RuntimeError(f"A2A task ended in state {TaskState.Name(status.state)}")
                    if tool_calls is not None and status.HasField("message"):
                        tool_calls.extend(_tool_calls(status.message.parts))
            return "\n".join(answer).strip()
        finally:
            close = getattr(client, "close", None)
            if close is not None:
                await close()


def send_message(text: str, url: str | None = None, timeout: float | None = None,
                 tool_calls: list[str] | None = None, retries: int = 1) -> str:
    """Send one A2A message and return the agent's text answer. Pass a list as tool_calls to also get
    the names of the tools the agent called while answering.

    A task that ends in FAILED (for example a one-off model error such as Bedrock's "invalid sequence as part
    of ToolUse") is sent once more; an agent that cannot be reached is not retried."""
    settings = get_settings()
    target = url or settings.a2a_reporter_url
    for attempt in range(retries + 1):
        if tool_calls is not None:
            tool_calls.clear()
        try:
            return strip_thinking(run_sync(_send(target, text, timeout or settings.a2a_timeout_seconds,
                                                 tool_calls)))
        except RuntimeError as exc:
            if "TASK_STATE_FAILED" not in str(exc) or attempt == retries:
                raise
            log.warning("A2A task at %s failed (%s); sending it once more", target, exc)
    raise RuntimeError("unreachable")


def request_summary(facts: dict[str, Any], url: str | None = None) -> str | None:
    """Ask the ADK Insight Reporter for the auditor summary. None if A2A is off or anything fails."""
    settings = get_settings()
    if not settings.a2a_enabled:
        return None
    target = url or settings.a2a_reporter_url
    payload = json.dumps(facts, ensure_ascii=False, default=str)
    with observability.observe("a2a: insight_reporter", as_type="agent", input=payload,
                               metadata={"protocol": "a2a", "url": target}) as obs:
        started = time.monotonic()
        try:
            summary = send_message(payload, url=target)
        except Exception as exc:  # noqa: BLE001
            log.warning("A2A Insight Reporter unavailable (%s): %s", target, exc)
            observability.update(obs, level="WARNING", status_message=str(exc)[:300])
            return None
        observability.update(obs, output=summary)
        log.info("A2A message/send -> insight_reporter (%s) ok in %.2f s, %d characters", target,
                 time.monotonic() - started, len(summary or ""))
    return summary or None


def ask_assistant(request: dict[str, Any], url: str | None = None) -> dict[str, Any] | None:
    """Ask the ADK Invoice Assistant about one invoice. request: invoice_id, invoice_no, vendor_id,
    po_number, question. Returns {"answer", "tools", "seconds"}, or None if A2A is off or anything fails."""
    settings = get_settings()
    if not (settings.a2a_enabled and settings.a2a_assistant_enabled):
        return None
    target = url or settings.a2a_assistant_url
    payload = json.dumps(request, ensure_ascii=False, default=str)
    calls: list[str] = []
    with observability.observe("a2a: invoice_assistant", as_type="agent", input=payload,
                               metadata={"protocol": "a2a", "url": target}) as obs:
        started = time.monotonic()
        try:
            answer = send_message(payload, url=target, timeout=settings.a2a_assistant_timeout_seconds,
                                  tool_calls=calls)
        except Exception as exc:  # noqa: BLE001
            log.warning("A2A Invoice Assistant unavailable (%s): %s", target, exc)
            observability.update(obs, level="WARNING", status_message=str(exc)[:300])
            return None
        seconds = round(time.monotonic() - started, 2)
        tools = list(dict.fromkeys(calls))  # unique, in the order they were first called
        observability.update(obs, output=answer, metadata={"protocol": "a2a", "url": target, "mcp_tools": tools})
        log.info("A2A message/send -> invoice_assistant (%s) ok in %.2f s, MCP tools used: %s", target, seconds,
                 ", ".join(tools) or "none")
    return {"answer": (answer or "").strip(), "tools": tools, "seconds": seconds}


def agent_card(url: str | None = None, timeout: float = 3.0) -> dict[str, Any] | None:
    """Discover an A2A agent: its card says who it is, what skills it has and where to send messages."""
    base = (url or get_settings().a2a_reporter_url).rstrip("/")
    try:
        response = httpx.get(base + CARD_PATH, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as exc:  # noqa: BLE001
        log.debug("no agent card at %s: %s", base, exc)
        return None
