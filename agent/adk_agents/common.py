"""Shared parts of the Google ADK agents: model, MCP toolset, RAI callbacks and the A2A app.

Both ADK agents are LlmAgents that discover their tools on the MCP server (tools/mcp_server.py,
127.0.0.1:8003) and are served over A2A:

  agent                 file           A2A port  MCP tools (allow-list)
  Insight Reporter      reporter.py    8002      vendor_history, invoice_report, erp_lookup
  Invoice Assistant     assistant.py   8004      invoice_report, erp_lookup, vendor_history, semantic_retriever

The model is REASONING_MODEL through LiteLLM (Nova Lite on Bedrock, or the Ollama model), the same
gateway the LangGraph agents use.

RAI guardrails as ADK callbacks (the same for both agents)
  before_model  untrusted text in the request is scanned; instruction-like phrases are neutralised
  before_tool   only the agent's allow-listed tools may run, with size-limited arguments
  after_tool    text a tool returns (invoice text, stored summaries) is scanned and neutralised the same way
  after_model   card numbers, bank accounts and secrets are masked in the reply
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable

from config.settings import get_settings
from services import guardrails, observability

log = logging.getLogger(__name__)
MAX_ARG_CHARS = 200
MCP_TIMEOUT_SECONDS = 60  # an MCP tool call that embeds a query (semantic_retriever) can take a while on Ollama
# Amazon Nova writes <thinking> before each tool call and counts it as output: with a small limit the tool call
# is cut off and Bedrock answers "Model produced invalid sequence as part of ToolUse". AWS's Nova tool-use guide
# recommends a generous maxTokens and greedy decoding (temperature 0, topK 1).
MAX_OUTPUT_TOKENS = 3000


def _text_parts(content: Any) -> list[Any]:
    return [p for p in (getattr(content, "parts", None) or []) if getattr(p, "text", None)]


def agent_name(context: Any, default: str = "adk") -> str:
    return getattr(context, "agent_name", None) or default


def request_json(context: Any) -> dict[str, Any]:
    """The JSON object the A2A caller sent (the user message that started this invocation), or {}."""
    for part in _text_parts(getattr(context, "user_content", None)):
        try:
            value = json.loads(part.text)
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return {}


def before_model(callback_context: Any, llm_request: Any) -> None:
    """Defuse instruction-like phrases that came in with the (partly document-derived) request.

    Runs before every model call of the invocation (the first call and the one after each tool result);
    the phrases are neutralised every time, but recorded in the audit trail only once."""
    state = getattr(callback_context, "state", None)
    for content in llm_request.contents or []:
        if getattr(content, "role", "") != "user":
            continue
        for part in _text_parts(content):
            flags = guardrails.scan_document(part.text)
            if not flags:
                continue
            part.text = guardrails.neutralize(part.text)
            try:
                already = bool(state.get("temp:rai_recorded")) if state is not None else False
                if not already:
                    guardrails.record("adk", flags)
                    if state is not None:
                        state["temp:rai_recorded"] = True
            except Exception:  # noqa: BLE001  (state handling must never stop the agent)
                guardrails.record("adk", flags)
    return None


def after_model(callback_context: Any, llm_response: Any) -> Any:
    parts = _text_parts(getattr(llm_response, "content", None))
    if not parts:
        return None
    text = "\n".join(p.text for p in parts)
    for part in parts:
        part.text, found = guardrails.mask_sensitive(part.text)
        if found:
            guardrails.record("adk", [{"rule": "masked", "match": n} for n in found])
    with observability.observe(f"adk: {agent_name(callback_context)}", as_type="generation",
                               model=get_settings().reasoning_model, output=text,
                               metadata={"framework": "google-adk", "protocol": "a2a"}):
        pass
    return llm_response


def _neutralize(value: Any, flags: list[dict]) -> Any:
    if isinstance(value, str):
        found = guardrails.scan_document(value)
        if found:
            flags.extend(found)
            return guardrails.neutralize(value)
        return value
    if isinstance(value, dict):
        return {k: _neutralize(v, flags) for k, v in value.items()}
    if isinstance(value, list):
        return [_neutralize(v, flags) for v in value]
    return value


def after_tool(tool: Any, args: dict[str, Any], tool_context: Any, tool_response: Any) -> Any:
    """Tool results can carry invoice text (semantic_retriever) or stored summaries: treat them as data."""
    flags: list[dict] = []
    cleaned = _neutralize(tool_response, flags)
    if not flags:
        return None
    # An MCP result carries the same text twice (content + structuredContent): record each phrase once,
    # and once per invocation, like before_model.
    unique = list({(f["rule"], f.get("match", "").lower()): f for f in flags}.values())[:5]
    state = getattr(tool_context, "state", None)
    try:
        recorded = set(state.get("temp:rai_tool_matches") or []) if state is not None else set()
        new = [f for f in unique if f.get("match", "").lower() not in recorded]
        if new:
            guardrails.record("adk", new)
            if state is not None:
                state["temp:rai_tool_matches"] = sorted(recorded | {f.get("match", "").lower() for f in new})
    except Exception:  # noqa: BLE001  (state handling must never stop the agent)
        guardrails.record("adk", unique)
    log.info("ADK %s: instruction-like text in the %s result was neutralised", agent_name(tool_context),
             getattr(tool, "name", "tool"))
    return cleaned


ArgFixer = Callable[[dict[str, Any], Any], "str | None"]


def tool_guard(name: str, allowed: list[str], label: str,
               fixers: dict[str, ArgFixer] | None = None) -> Callable[..., Any]:
    """before_tool callback: the allow-list, an argument size limit, optional per-tool argument fixes
    (they may edit args in place, or return an error text for the model), and one log line per call."""

    def before_tool(tool: Any, args: dict[str, Any], tool_context: Any) -> dict[str, Any] | None:
        tool_name = getattr(tool, "name", "")
        if tool_name not in allowed:
            guardrails.record("tool", [{"rule": "tool_not_allowed", "match": f"{name}: {tool_name}"}],
                              action="blocked")
            return {"error": f"tool {tool_name} is not allowed for {label}"}
        if any(isinstance(v, str) and len(v) > MAX_ARG_CHARS for v in args.values()):
            return {"error": "tool arguments are too long"}
        fixer = (fixers or {}).get(tool_name)
        if fixer is not None:
            problem = fixer(args, tool_context)
            if problem:
                return {"error": problem}
        log.info("ADK %s -> MCP tools/call %s %s", name, tool_name, {k: v for k, v in args.items() if v is not None})
        return None

    return before_tool


def default_model() -> Any:
    from google.adk.models.lite_llm import LiteLlm

    from services.llm import provider_kwargs

    settings = get_settings()
    kwargs = provider_kwargs(settings.reasoning_model)
    if "nova" in settings.reasoning_model:
        kwargs["top_k"] = 1  # LiteLLM sends it as additionalModelRequestFields.inferenceConfig.topK (greedy)
    return LiteLlm(model=settings.reasoning_model, timeout=settings.llm_timeout_seconds, **kwargs)


def build_llm_agent(*, name: str, description: str, instruction: str, tools: list[str],
                    before_tool: Callable[..., Any], model: Any = None, mcp_url: str | None = None,
                    max_output_tokens: int = MAX_OUTPUT_TOKENS):
    """An ADK LlmAgent whose tools are discovered on the MCP server, filtered to `tools`."""
    from google.adk.agents import LlmAgent
    from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams
    from google.genai import types

    settings = get_settings()
    toolsets = []
    if settings.mcp_enabled:
        toolsets.append(McpToolset(
            connection_params=StreamableHTTPConnectionParams(url=mcp_url or settings.mcp_url,
                                                             timeout=MCP_TIMEOUT_SECONDS),
            tool_filter=list(tools)))
    return LlmAgent(
        name=name,
        model=model or default_model(),
        description=description,
        instruction=instruction,
        tools=toolsets,
        generate_content_config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_output_tokens),
        before_model_callback=before_model,
        after_model_callback=after_model,
        before_tool_callback=before_tool,
        after_tool_callback=after_tool,
    )


def build_a2a_app(agent: Any, host: str, port: int):
    """Starlette app serving an ADK agent over A2A (JSON-RPC), with its agent card for discovery."""
    from google.adk.a2a.utils.agent_to_a2a import to_a2a

    return to_a2a(agent, host=host, port=port)
