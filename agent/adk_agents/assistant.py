"""Invoice Assistant agent: the second Google ADK agent, served over A2A, working with MCP tools.

The spec asks for agents in two frameworks (LangGraph and Google ADK) whose discovery, invocation and
communication follow A2A, with tools found and called over MCP. The Insight Reporter (reporter.py)
writes the summary inside the pipeline; this agent answers an auditor's questions about one invoice:

  Streamlit invoice page, "Ask the ADK agent"         streamlit_ui/views/invoices.py
      |  POST /invoices/{invoice_id}/assistant          agent/app.py  (question guardrail first)
      |  A2A  agent card + message/send                 services/a2a_client.ask_assistant
      v
  ADK Invoice Assistant (this file), A2A server on agent:8004, card at /.well-known/agent-card.json
      |  MCP  tools/list + tools/call                   tools/mcp_server.py on 127.0.0.1:8003
      v
  invoice_report, erp_lookup, vendor_history, semantic_retriever   (the model picks them per question)

Examples: "Why does this invoice need review?", "What does the PO say for line 1?", "Has this vendor
had GST problems before?", "What are the payment terms?". The agent is read-only: it cannot change a
decision, a field or a correction. Its answer is checked again by the agent API (masking, and it must
not state a different outcome than the audit rules).

RAI guardrails are the shared ADK callbacks (common.py), plus: semantic_retriever always searches the
invoice named in the request (the model cannot widen it to other invoices) and returns at most 6 chunks.
"""
from __future__ import annotations

import uuid
from typing import Any

from adk_agents import common
from config.rules import get_prompts
from config.settings import get_settings

AGENT_NAME = "invoice_assistant"
ASSISTANT_TOOLS = ["invoice_report", "erp_lookup", "vendor_history", "semantic_retriever"]
DESCRIPTION = ("Invoice Assistant: answers an auditor's questions about one audited invoice, looking up the stored "
               "audit, the ERP records, the vendor's history and the invoice text with MCP tools.")
MAX_CHUNKS = 6


def _request_invoice_id(tool_context: Any) -> str | None:
    try:
        return str(uuid.UUID(str(common.request_json(tool_context).get("invoice_id"))))
    except (TypeError, ValueError):
        return None


def _scope_retriever(args: dict[str, Any], tool_context: Any) -> str | None:
    """Semantic search stays inside the invoice the auditor is looking at, with a few chunks only."""
    invoice_id = _request_invoice_id(tool_context)
    if invoice_id is None:
        try:
            invoice_id = str(uuid.UUID(str(args.get("invoice_id"))))
        except (TypeError, ValueError):
            return "semantic_retriever needs the invoice_id from the request"
    args["invoice_id"] = invoice_id
    args.pop("vendor", None)
    try:
        args["top_k"] = max(1, min(int(args.get("top_k") or MAX_CHUNKS), MAX_CHUNKS))
    except (TypeError, ValueError):
        args["top_k"] = MAX_CHUNKS
    return None


def _default_exclude(args: dict[str, Any], tool_context: Any) -> str | None:
    """vendor_history counts the vendor's OTHER invoices, so the current one is left out by default."""
    if not args.get("exclude_invoice_id"):
        invoice_id = _request_invoice_id(tool_context)
        if invoice_id:
            args["exclude_invoice_id"] = invoice_id
    return None


before_tool = common.tool_guard(AGENT_NAME, ASSISTANT_TOOLS, "the Invoice Assistant",
                                fixers={"semantic_retriever": _scope_retriever, "vendor_history": _default_exclude})


def instruction() -> str:
    prompts = get_prompts()
    persona = prompts.get("personas", {}).get("assistant", "")
    return f"{persona}\n\n{prompts['adk_invoice_assistant']['instruction']}".strip()


def build_agent(model: Any = None, mcp_url: str | None = None):
    """The ADK LlmAgent. `model` may be any ADK BaseLlm (tests pass a fake one)."""
    return common.build_llm_agent(name=AGENT_NAME, description=DESCRIPTION, instruction=instruction(),
                                  tools=ASSISTANT_TOOLS, before_tool=before_tool, model=model, mcp_url=mcp_url)


def build_a2a_app(agent: Any = None, host: str | None = None, port: int | None = None):
    """Starlette app serving the assistant over A2A (JSON-RPC) with its agent card."""
    settings = get_settings()
    return common.build_a2a_app(agent or build_agent(), host=host or settings.a2a_public_host,
                                port=port or settings.a2a_assistant_port)
