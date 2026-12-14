"""System status and maintenance actions (all performed by the agent)."""
import pandas as pd
import streamlit as st

from ui import agent_client, db

st.title("System")

health = agent_client.health()
st.subheader("Services")
deps = health.get("dependencies", {})
names = ["postgres", "qdrant", "redis", "mock-erp"] + (["ollama"] if "ollama" in deps else [])
cols = st.columns(len(names) + 1)
cols[0].metric("Agent", {"ok": "Online", "degraded": "Degraded"}.get(health.get("status"), "Unreachable"))
for col, name in zip(cols[1:], names):
    col.metric(name, "Up" if deps.get(name) else ("Down" if deps else "Unknown"))
llm = health.get("llm") or {}
if llm:
    where = "local Ollama on the host" if llm.get("provider") == "ollama" else "AWS Bedrock"
    short = lambda m: (m or "?").split("/", 1)[-1]  # "ollama_chat/qwen2.5:7b" -> "qwen2.5:7b"  # noqa: E731
    st.caption(f"Model: `{short(llm.get('model'))}` · embeddings: `{short(llm.get('embedding_model'))}` · {where}")
st.caption("Redis is only a cache: if it is down the system is slower, not broken.")
if "ollama" in deps and not deps["ollama"]:
    st.warning("The agent cannot reach Ollama. Start the Ollama app on your computer, then try again.")

st.subheader("Agents and protocols")
info = agent_client.integrations()
if not info:
    st.caption("The agent did not report its integrations (it may be starting).")
else:
    a2a, mcp, lf = info.get("a2a", {}), info.get("mcp", {}), info.get("langfuse", {})
    card = a2a.get("agent_card") or {}
    helper = a2a.get("assistant") or {}
    helper_card = helper.get("agent_card") or {}
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("A2A reporter", "Online" if card else ("Off" if not a2a.get("enabled") else "Not reachable"),
              help="Google ADK Insight Reporter, called by the LangGraph Reporting agent over the A2A protocol.")
    c2.metric("A2A assistant", "Online" if helper_card else ("Off" if not helper.get("enabled") else "Not reachable"),
              help="Google ADK Invoice Assistant: answers questions on the invoice page (Ask the ADK agent), over "
                   "A2A, using MCP tools.")
    c3.metric("MCP tools", len(mcp.get("tools", [])) if mcp.get("running") else ("Off" if not mcp.get("enabled") else "Down"),
              help="Every agent tool is published on the MCP server; the LangGraph agents and the two ADK agents "
                   "discover them there (tools/list) and call them there (tools/call).")
    c4.metric("Langfuse tracing", "On" if lf.get("enabled") else "Off",
              help="Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env to trace every agent, tool and model call.")
    c5.metric("RAI guardrails", "On" if (info.get("guardrails") or {}).get("enabled") else "Off")
    for agent_card in (card, helper_card):
        if agent_card:
            st.caption(f"Agent card: **{agent_card.get('name')}** · {agent_card.get('description')} · "
                       f"`{agent_card.get('url')}`")
    if mcp.get("tools"):
        st.caption("Published on MCP: " + ", ".join(f"`{t}`" for t in mcp["tools"]))
    routing = mcp.get("client") or {}
    if routing.get("enabled"):
        line = f"Tool calls by the agents over MCP since the agent started: **{routing.get('calls', 0)}**"
        if routing.get("local_fallbacks"):
            line += f" · ran in-process because MCP was unavailable: **{routing['local_fallbacks']}**"
        st.caption(line)
    elif routing:
        st.caption("TOOLS_VIA_MCP is off: the agents call their tools in-process.")
    models = info.get("models") or {}
    if models:
        short = lambda m: (m or "?").split("/", 1)[-1]  # noqa: E731
        st.caption(f"Models · translation `{short(models.get('translation'))}` · answers `{short(models.get('rag'))}` · "
                   f"parsing and summaries `{short(models.get('reasoning'))}` · scans `{short(models.get('vision'))}`. "
                   "A model the account cannot use falls back to the main model.")
    tool_rows = agent_client.tools()
    if tool_rows:
        with st.expander("Agent tools"):
            calls = routing.get("calls_by_tool") or {}
            st.dataframe(pd.DataFrame([{"Tool": t["title"], "Used by": t["agent"], "On MCP": "yes" if t["mcp"] else "no",
                                        "Writes": "no" if t.get("read_only", True) else "yes",
                                        "Calls a model": "yes" if t["uses_llm"] else "no",
                                        "Calls over MCP": calls.get(t["name"], 0)} for t in tool_rows]),
                         hide_index=True)

st.subheader("Responsible AI")
st.caption("Guardrails block unsafe questions before any model sees them, flag instructions hidden in invoices, "
           "check every summary against the rule-based decision and mask card and bank numbers.")
gevents = db.guardrail_events()
if gevents:
    st.dataframe(pd.DataFrame([{
        "When": e["created_at"], "Where": e["stage"], "Rule": e["rule"], "Action": e["action"],
        "Invoice": e["invoice_number"] or "", "Detail": (e["detail"] or "")[:120],
    } for e in gevents]), hide_index=True)
else:
    st.caption("No guardrail events yet.")

st.subheader("Search index (Qdrant)")
status = db.index_status()
st.write(f"**{status['indexed']}** of **{status['processed']}** processed invoices are indexed for questions.")
st.caption("The index is built from the text and reports stored in PostgreSQL, so it can always be rebuilt "
           "without re-reading any invoice file.")
c1, c2 = st.columns(2)
if c1.button("Rebuild search index from the database", icon=":material/sync:"):
    with st.spinner("Re-chunking and re-embedding stored text…"):
        try:
            result = agent_client.reindex()
            st.success(f"Indexed {result['invoices']} invoices ({result['chunks']} chunks), "
                       f"{result['failed']} failed.")
        except agent_client.AgentError as exc:
            st.error(str(exc))
if c2.button("Resume interrupted runs", icon=":material/play_arrow:",
             help="Finishes any invoice whose processing stopped part-way, from its last saved checkpoint."):
    with st.spinner("Resuming…"):
        try:
            result = agent_client.resume()
            st.success(f"Resumed {result['resumed']} run(s).")
        except agent_client.AgentError as exc:
            st.error(str(exc))

st.subheader("Recent file activity")
events = db.file_events()
if events:
    st.dataframe(pd.DataFrame([{
        "When": e["created_at"], "Event": e["event"], "File": e["file_path"].rsplit("/", 1)[-1],
        "Detail": e["detail"] or "",
    } for e in events]), hide_index=True)
else:
    st.caption("No files detected yet.")
