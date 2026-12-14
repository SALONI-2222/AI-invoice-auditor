"""Calls to the agent's HTTP API (http://agent:8000). Every change the auditor makes goes through here."""
from __future__ import annotations

from typing import Any

import httpx

from ui.config import get_settings


class AgentError(RuntimeError):
    pass


def _request(method: str, path: str, **kwargs: Any) -> Any:
    settings = get_settings()
    try:
        response = httpx.request(method, settings.agent_url.rstrip("/") + path,
                                 timeout=kwargs.pop("timeout", settings.agent_timeout_seconds), **kwargs)
    except httpx.HTTPError as exc:
        raise AgentError(f"The agent service is not reachable ({exc.__class__.__name__}).") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise AgentError(f"The agent refused the request ({response.status_code}): {detail}")
    return response.json()


def health() -> dict:
    """Never raises: returns a status dict even when the agent is down."""
    settings = get_settings()
    try:
        response = httpx.get(settings.agent_url.rstrip("/") + "/health", timeout=5)
        return response.json()
    except (httpx.HTTPError, ValueError):
        return {"status": "unreachable", "dependencies": {}}


def upload(file_name: str, data: bytes) -> dict:
    """Send an invoice file to the agent; it lands in the incoming folder and is audited automatically."""
    return _request("POST", "/upload", params={"file_name": file_name}, content=data,
                    headers={"content-type": "application/octet-stream"}, timeout=60)


def ask(question: str, invoice_no: str | None = None) -> dict:
    return _request("POST", "/ask", json={"question": question, "invoice_no": invoice_no})


def ask_assistant(invoice_id: str, question: str) -> dict:
    """Question about one invoice for the Google ADK Invoice Assistant (A2A + MCP tools, via the agent)."""
    return _request("POST", f"/invoices/{invoice_id}/assistant", json={"question": question})


def add_corrections(invoice_id: str, corrected_by: str, corrections: list[dict], revalidate: bool = True) -> dict:
    return _request("POST", f"/invoices/{invoice_id}/corrections",
                    json={"corrected_by": corrected_by, "corrections": corrections, "revalidate": revalidate})


def revalidate(invoice_id: str) -> dict:
    return _request("POST", f"/invoices/{invoice_id}/revalidate")


def checkpoints(invoice_id: str) -> dict:
    return _request("GET", f"/invoices/{invoice_id}/checkpoints", timeout=30)


def reindex() -> dict:
    return _request("POST", "/admin/reindex")


def resume() -> dict:
    return _request("POST", "/admin/resume")


def integrations() -> dict:
    """A2A agent card, MCP tools, Langfuse, guardrails and models. Never raises."""
    try:
        return _request("GET", "/integrations", timeout=10)
    except AgentError:
        return {}


def tools() -> list[dict]:
    try:
        return _request("GET", "/tools", timeout=10)["tools"]
    except (AgentError, KeyError):
        return []

