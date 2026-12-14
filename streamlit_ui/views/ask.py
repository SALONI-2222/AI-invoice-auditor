"""Ask questions about processed invoices (agent POST /ask: SQL route or RAG with reflection)."""
import streamlit as st

from ui import agent_client, db

st.title("Ask about invoices")
st.caption("Ask in plain English. Counting and listing questions are answered from the database; "
           "\"why\" and \"what\" questions are answered from the invoices and their audit reports.")

numbers = [r["invoice_number"] for r in db.list_invoices(limit=500) if r["invoice_number"]]
scope = st.selectbox("Answer from", options=[None] + numbers,
                     format_func=lambda n: "All processed invoices" if n is None else f"Only invoice {n}")

chat: list[dict] = st.session_state.setdefault("chat", [])
EXAMPLES = ["How many invoices need review?", "Why was the last invoice flagged?",
            "Which invoices have a GST problem?", "List invoices from VEND-001"]


def show(entry: dict) -> None:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        if entry.get("error"):
            st.error(entry["error"])
            return
        result = entry["result"]
        if result.get("blocked"):
            st.warning(result["answer"], icon=":material/shield:")
            st.caption("Stopped by a Responsible AI guardrail before any model was called.")
            return
        st.markdown(result["answer"] or "No answer.")
        notes = {f["rule"] for f in (result.get("guardrail") or {}).get("flags", [])}
        if "masked" in notes:
            st.caption(":material/shield: Card or bank account numbers were masked in this answer.")
        if "uncited_answer" in notes:
            st.caption(":orange[:material/shield: This answer does not cite its sources. Check them below.]")
        if result.get("route") == "sql":
            st.caption("Answered from the audit database.")
        elif not result.get("sources"):
            st.caption("No matching invoice documents were found.")
        else:
            score = result.get("score")
            st.caption(f"Answered from invoice documents · quality score "
                       f"{'—' if score is None else f'{score:.2f}'} · {result.get('attempts', 1)} attempt(s)")
            if result.get("low_confidence"):
                st.warning("Low confidence: the answer could not be fully verified against the documents. "
                           "Check the invoice before acting on it.")
            if result.get("sources"):
                with st.expander("Sources"):
                    for s in result["sources"]:
                        kind = "audit report" if s.get("source_type") == "report" else "invoice text"
                        st.write(f"[{s['ref']}] Invoice {s.get('invoice_no') or '?'} ({kind})")
                        if s.get("text"):
                            st.caption(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))


for entry in chat:
    show(entry)

picked = None
if not chat:
    st.markdown("Try one of these:")
    for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        if col.button(example, width="stretch"):
            picked = example
question = st.chat_input("Type your question…") or picked

if question:
    with st.spinner("Searching the processed invoices…"):
        try:
            entry = {"question": question, "result": agent_client.ask(question, scope)}
        except agent_client.AgentError as exc:
            entry = {"question": question, "error": str(exc)}
    chat.append(entry)
    st.rerun()

if chat and st.button("Clear conversation", icon=":material/delete:"):
    st.session_state["chat"] = []
    st.rerun()
