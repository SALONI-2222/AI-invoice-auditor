"""Insight Reporter agent, built with Google ADK and served over the Agent-to-Agent (A2A) protocol.

Why this agent is in ADK: the spec asks for agents in two frameworks that talk over A2A. The
processing pipeline and the RAG agents are LangGraph graphs; the Insight Reporter, which writes the
human-readable part of the audit report, is a Google ADK LlmAgent:

  LangGraph Reporting agent (nodes/report.py)
      | decision made by rules (Insight Reporter Tool), then:
      |  A2A  message/send  {audit facts as JSON}            services/a2a_client.py
      v
  ADK Insight Reporter (this file), A2A server on agent:8002, agent card at /.well-known/agent-card.json
      |  MCP  tools/list + tools/call                        tools/mcp_server.py on 127.0.0.1:8003
      v
  vendor_history, invoice_report, erp_lookup (discovered at run time, read-only)

The model is LLM_MODEL/REASONING_MODEL through LiteLLM (Nova Lite on Bedrock), the same gateway the
LangGraph agents use. The agent never decides the outcome: it receives the decision and explains it.

RAI guardrails are ADK callbacks shared with the Invoice Assistant (adk_agents/common.py):
  before_model  untrusted text in the request is scanned; instruction-like phrases are neutralised
  before_tool   only the three allow-listed tools may run, with size-limited arguments
  after_tool    text a tool returns is scanned and neutralised the same way
  after_model   card numbers, bank accounts and secrets are masked in the reply
The LangGraph side checks the returned summary again (it must state the rule-based recommendation)
and falls back to its own LLM summary, then a template, if anything is wrong.
"""
from __future__ import annotations

import logging
from typing import Any

from adk_agents import common
from config.rules import get_prompts
from config.settings import get_settings

log = logging.getLogger(__name__)
AGENT_NAME = "insight_reporter"
REPORTER_TOOLS = ["vendor_history", "invoice_report", "erp_lookup"]
DESCRIPTION = ("Insight Reporter: writes the 2-4 sentence auditor summary of an invoice audit from the audit facts, "
               "and notes recurring vendor problems using the audit trail tools.")

# The callbacks (kept under their old names for anything that imports them from here)
before_model = common.before_model
after_model = common.after_model
after_tool = common.after_tool
before_tool = common.tool_guard(AGENT_NAME, REPORTER_TOOLS, "the Insight Reporter")


def instruction() -> str:
    prompts = get_prompts()
    persona = prompts.get("personas", {}).get("reporter", "")
    return f"{persona}\n\n{prompts['adk_insight_reporter']['instruction']}".strip()


def build_agent(model: Any = None, mcp_url: str | None = None):
    """The ADK LlmAgent. `model` may be any ADK BaseLlm (tests pass a fake one)."""
    return common.build_llm_agent(name=AGENT_NAME, description=DESCRIPTION, instruction=instruction(),
                                  tools=REPORTER_TOOLS, before_tool=before_tool, model=model, mcp_url=mcp_url)


def build_a2a_app(agent: Any = None, host: str | None = None, port: int | None = None):
    """Starlette app serving the agent over A2A (JSON-RPC) with an agent card for discovery."""
    settings = get_settings()
    return common.build_a2a_app(agent or build_agent(), host=host or settings.a2a_public_host,
                                port=port or settings.a2a_port)
