"""Invoices: find an invoice, see why it was flagged, correct values and re-validate, and ask the
Google ADK Invoice Assistant about it (POST /invoices/{id}/assistant: A2A to the ADK agent, MCP tools).

Corrections are sent to the agent (POST /invoices/{id}/corrections). The agent
INSERTs them into audit.human_feedback (the original extraction is never
overwritten) and re-runs validation; this page only reads the results.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from ui import agent_client, db
from ui.components import (CORRECTABLE_FIELDS, HEADER_COLUMN, LINE_COLUMN, OUTCOME, SEVERITY, amount, confidence,
                           money, outcome_badge, outcome_label, outcome_of, text)

st.title("Invoices")

# --------------------------------------------------------------------------- flash message from the last action
if flash := st.session_state.pop("flash", None):
    getattr(st, flash[0])(flash[1])

# --------------------------------------------------------------------------- filters + list
f1, f2, f3 = st.columns([2, 3, 2])
search = f1.text_input("Search", placeholder="Invoice no, vendor, PO or file name")
outcomes = f2.multiselect("Outcome", options=list(OUTCOME), format_func=lambda o: OUTCOME[o][0],
                          placeholder="All outcomes")
vendor = f3.selectbox("Vendor", options=[None] + db.vendors(), format_func=lambda v: "All vendors" if v is None else v)

rows = db.list_invoices(search=search, outcomes=outcomes or None, vendor=vendor)
if not rows:
    st.info("No invoices match these filters.")
    st.stop()

listing = pd.DataFrame([{
    "Invoice": r["invoice_number"] or r["file_name"],
    "Vendor": r["vendor_id"] or "—",
    "PO": r["po_number"] or "—",
    "Date": r["invoice_date"],
    "Total": money(r["total_amount"], r["currency"]),
    "Outcome": outcome_label(r),
    "Language": (r["source_language"] or "—").upper(),
    "File": r["file_name"],
} for r in rows])
event = st.dataframe(listing, hide_index=True, on_select="rerun", selection_mode="single-row", key="invoice_table",
                     height="auto" if len(rows) <= 10 else 400)
if event.selection.rows:
    st.session_state["invoice_id"] = str(rows[event.selection.rows[0]]["invoice_id"])

invoice_id = st.session_state.get("invoice_id")
if not invoice_id:
    st.caption("Select an invoice to see its audit details.")
    st.stop()
invoice = db.get_invoice(invoice_id)
if invoice is None:
    st.session_state.pop("invoice_id", None)
    st.stop()

# --------------------------------------------------------------------------- invoice header
st.divider()
run = db.latest_completed_run(invoice_id)
issues = db.discrepancies(run["run_id"]) if run else []
report = run["report_json"] if run and run["report_json"] else {}
lines = db.line_items(invoice_id)
feedback = db.feedback(invoice_id)

title_col, badge_col = st.columns([5, 1])
title_col.subheader(f"Invoice {invoice['invoice_number'] or invoice['file_name']}")
with badge_col:
    outcome_badge(outcome_of(invoice))

facts = [
    ("Vendor", f"{invoice['vendor_id'] or '—'}" + (f" · {invoice['vendor_name']}" if invoice["vendor_name"] else "")),
    ("PO number", invoice["po_number"] or "—"),
    ("Invoice date", text(invoice["invoice_date"])),
    ("Total", money(invoice["total_amount"], invoice["currency"])),
    ("Language", (invoice["source_language"] or "—").upper() + (
        f" · translated, {confidence(invoice['translation_confidence'])} confidence"
        if invoice["source_language"] not in (None, "en") else "")),
]
for col, (label, value) in zip(st.columns([3, 2, 2, 2, 3]), facts):
    col.caption(label)
    col.markdown(f"**{value}**")

if invoice["processing_status"] == "failed":
    st.error(f"Processing failed at **{invoice['failed_step']}**: {invoice['error_message']}")
elif run and run["summary"]:
    st.info(run["summary"])
    writer = {"adk-a2a": "Summary written by the Insight Reporter agent (Google ADK, over A2A)",
              "llm": "Summary written by the reporting model (the Google ADK agent's summary was not available or "
                     "did not pass the guardrail check: see System, Responsible AI)",
              "template": "Summary from the report template"}
    if report.get("summary_source") in writer:
        st.caption(writer[report["summary_source"]] + ". The recommendation itself always comes from the audit rules.")
for warning in report.get("warnings", []):
    st.caption(f":orange[⚠] {warning}")

# A keyed horizontal radio (not st.tabs) so the chosen view survives the reruns that buttons trigger.
VIEWS = {"issues": f"Discrepancies ({len(issues)})", "lines": "Line items", "correct": "Correct & re-validate",
         "text": "Invoice text", "erp": "ERP data used", "history": "History", "report": "Report",
         "assistant": "Ask the ADK agent"}
view = st.radio("View", options=list(VIEWS), format_func=VIEWS.get, horizontal=True,
                key=f"view-{invoice_id}", label_visibility="collapsed")

# --------------------------------------------------------------------------- discrepancies
if view == "issues":
    if not run:
        st.caption("This invoice has not been validated yet.")
    elif not issues:
        st.success("No discrepancies: the invoice matches its purchase order and the ERP master data.")
    else:
        st.dataframe(pd.DataFrame([{
            "Severity": SEVERITY.get(d["severity"], (d["severity"],))[0],
            "Problem": d["message"],
            "Field": d["field_name"] + (f" (line {d['line_number']})" if d["line_number"] else ""),
            "On invoice": d["invoice_value"] or "—",
            "Expected / ERP": d["erp_value"] or "—",
            "Deviation %": text(d["deviation_pct"]),
            "Check": "Business (vs ERP)" if d["category"] == "business" else "Data (invoice itself)",
        } for d in issues]), hide_index=True)
        if report.get("reasons"):
            st.caption("Why this outcome: " + "; ".join(report["reasons"]))

# --------------------------------------------------------------------------- line items
if view == "lines":
    if lines:
        st.dataframe(pd.DataFrame([{
            "#": ln["line_number"], "Item code": ln["item_code"] or "—", "Description": ln["description"] or "—",
            "Qty": text(ln["quantity"]), "Unit price": amount(ln["unit_price"]), "Line total": amount(ln["line_total"]),
        } for ln in lines]), hide_index=True)
        t1, t2, t3 = st.columns(3)
        t1.metric("Subtotal", money(invoice["subtotal_amount"], invoice["currency"]))
        t2.metric("Tax", money(invoice["tax_amount"], invoice["currency"]),
                  f"{text(invoice['tax_rate_percent'])}% printed" if invoice["tax_rate_percent"] else None,
                  delta_color="off")
        t3.metric("Total", money(invoice["total_amount"], invoice["currency"]))
        st.caption("These are the values as originally extracted. Corrections are listed under History.")
    else:
        st.caption("No line items were extracted.")

# --------------------------------------------------------------------------- corrections
if view == "correct":
    st.markdown("Fix values the system read wrongly, then re-validate. "
                "Your corrections are stored separately; the original extraction is never overwritten.")
    pending_key = f"pending-{invoice_id}"
    pending: list[dict] = st.session_state.setdefault(pending_key, [])

    def current_value(field: str, line_no: int | None) -> str:
        for fb in feedback:  # newest first
            if fb["field_name"] == field and fb["line_number"] == line_no:
                return fb["corrected_value"] or ""
        money_fields = {"subtotal", "tax_amount", "total_amount", "unit_price", "total"}
        fmt = amount if field in money_fields else text
        if line_no is None:
            return fmt(invoice.get(HEADER_COLUMN[field]))
        match = next((ln for ln in lines if ln["line_number"] == line_no), None)
        return fmt(match.get(LINE_COLUMN[field])) if match else "—"

    labels = {f: label for f, label, _ in CORRECTABLE_FIELDS}
    is_line = {f: line for f, _, line in CORRECTABLE_FIELDS}
    c1, c2 = st.columns(2)
    field = c1.selectbox("Field to correct", options=[f for f, _, _ in CORRECTABLE_FIELDS],
                         format_func=lambda f: labels[f], key=f"field-{invoice_id}")
    line_no = None
    if is_line[field]:
        options = [ln["line_number"] for ln in lines] or [1]
        line_no = c2.selectbox("Line", options=options, key=f"line-{invoice_id}",
                               format_func=lambda n: f"Line {n}: " + next(
                                   (f"{ln['item_code'] or ''} {ln['description'] or ''}".strip()
                                    for ln in lines if ln["line_number"] == n), ""))
    st.caption(f"Current value: **{current_value(field, line_no)}**")
    with st.form(f"correction-{invoice_id}", clear_on_submit=True):
        new_value = st.text_input("Correct value", placeholder="e.g. 25.00")
        comment = st.text_input("Reason (optional)", placeholder="e.g. Agreed PO price")
        if st.form_submit_button("Add to corrections", icon=":material/add:"):
            if not new_value.strip():
                st.warning("Enter the correct value first.")
            else:
                pending.append({"field_name": field, "line_number": line_no,
                                "corrected_value": new_value.strip(), "comment": comment.strip() or None})
                st.rerun()

    if pending:
        st.markdown("**Corrections to save**")
        st.dataframe(pd.DataFrame([{
            "Field": labels[p["field_name"]] + (f" (line {p['line_number']})" if p["line_number"] else ""),
            "Current": current_value(p["field_name"], p["line_number"]),
            "New value": p["corrected_value"], "Reason": p["comment"] or "",
        } for p in pending]), hide_index=True)
        auditor = st.session_state.get("auditor", "").strip()
        b1, b2 = st.columns([2, 1])
        if b1.button("Save corrections and re-validate", type="primary", icon=":material/check:",
                     disabled=not auditor, help=None if auditor else "Enter your name in the sidebar first"):
            with st.spinner("Saving corrections and re-validating against the ERP…"):
                try:
                    result = agent_client.add_corrections(invoice_id, auditor, pending)
                    outcome = result.get("revalidation", {}).get("recommendation", "")
                    st.session_state[pending_key] = []
                    st.session_state["flash"] = ("success", f"Saved {result['saved']} correction(s). "
                                                 f"New outcome: **{OUTCOME.get(outcome, (outcome,))[0]}**.")
                except agent_client.AgentError as exc:
                    st.session_state["flash"] = ("error", str(exc))
            st.rerun()
        if b2.button("Clear list", icon=":material/delete:"):
            st.session_state[pending_key] = []
            st.rerun()
        if not auditor:
            st.caption(":orange[Enter your name in the sidebar to save corrections.]")

    st.divider()
    if st.button("Re-validate without changes", icon=":material/refresh:",
                 help="Re-checks the invoice against the current ERP data and existing corrections."):
        with st.spinner("Re-validating…"):
            try:
                result = agent_client.revalidate(invoice_id)
                outcome = result.get("recommendation", "")
                st.session_state["flash"] = ("success", f"Re-validated. Outcome: "
                                             f"**{OUTCOME.get(outcome, (outcome,))[0]}**.")
            except agent_client.AgentError as exc:
                st.session_state["flash"] = ("error", str(exc))
        st.rerun()

# --------------------------------------------------------------------------- extracted / translated text
if view == "text":
    st.caption(f"Read with **{invoice['extraction_method'] or '—'}** · language "
               f"**{(invoice['source_language'] or '—').upper()}** · translation confidence "
               f"**{confidence(invoice['translation_confidence'])}**")
    left, right = st.columns(2)
    left.markdown("**Original text (as read from the file)**")
    left.code(invoice["raw_extracted_text"] or "(no text)", language=None, wrap_lines=True)
    right.markdown("**English text (used for validation)**")
    right.code(invoice["translated_text"] or invoice["raw_extracted_text"] or "(no text)", language=None,
               wrap_lines=True)

# --------------------------------------------------------------------------- ERP evidence
if view == "erp":
    erp = report.get("erp_snapshot") or {}
    if not erp:
        st.caption("No ERP data recorded for this run.")
    else:
        if erp.get("unavailable"):
            st.error(f"The ERP service was unavailable: {erp['unavailable']}")
        vendor_rec, po = erp.get("vendor"), erp.get("po")
        v1, v2 = st.columns(2)
        with v1:
            st.markdown("**Vendor master**")
            if vendor_rec:
                st.write(f"{vendor_rec['vendor_id']} · {vendor_rec['vendor_name']} · {vendor_rec.get('country') or ''}"
                         f" · {vendor_rec.get('currency') or ''}")
            else:
                st.write(f"{erp.get('vendor_id') or 'No vendor id'}: not found in the ERP")
            if erp.get("vendor_id_from_po"):
                st.caption(f"The vendor id was not printed on the invoice; it was taken from {erp.get('po_number')}.")
        with v2:
            st.markdown("**Purchase order**")
            st.write(f"{po['po_number']} · vendor {po['vendor_id']} · {po['currency']}" if po
                     else f"{erp.get('po_number') or 'No PO number on the invoice'}: not found")
        if po and po.get("lines"):
            skus = erp.get("skus") or {}
            st.dataframe(pd.DataFrame([{
                "Item": ln["item_code"], "Description": ln.get("description") or "", "PO qty": ln.get("qty"),
                "PO unit price": f"{ln.get('unit_price')} {ln.get('currency') or ''}".strip(),
                "GST % (SKU master)": (skus.get(ln["item_code"]) or {}).get("gst_rate", "—"),
            } for ln in po["lines"]]), hide_index=True)
        st.caption("This is the exact ERP data the decision was based on (saved with the report).")

# --------------------------------------------------------------------------- history
if view == "history":
    st.markdown("**Validation runs**")
    st.dataframe(pd.DataFrame([{
        "Run": r["run_id"], "Type": "Re-validation" if r["trigger"] == "revalidation" else "First check",
        "Outcome": OUTCOME.get(r["recommendation"], (r["recommendation"] or "—",))[0],
        "Discrepancies": r["discrepancies"], "Started": r["started_at"], "Completed": r["completed_at"],
    } for r in db.runs(invoice_id)]), hide_index=True)
    st.markdown("**Human corrections**")
    if feedback:
        st.dataframe(pd.DataFrame([{
            "When": fb["corrected_at"], "By": fb["corrected_by"],
            "Field": fb["field_name"] + (f" (line {fb['line_number']})" if fb["line_number"] else ""),
            "Original": fb["original_value"] or "—", "Corrected to": fb["corrected_value"] or "—",
            "Reason": fb["comment"] or "", "Re-validated": "Yes" if fb["revalidated"] else "No",
        } for fb in feedback]), hide_index=True)
    else:
        st.caption("No corrections yet.")
    with st.expander("Processing steps (LangGraph checkpoints saved in PostgreSQL)"):
        if st.button("Load steps", key=f"steps-{invoice_id}"):
            try:
                threads = agent_client.checkpoints(invoice_id)["threads"]
                for thread_id, steps in threads.items():
                    st.markdown(f"`{thread_id}`")
                    done = [s["completed"][0] for s in steps if s["completed"] and s["completed"][0] != "__start__"]
                    st.text(" → ".join(done) or "(no steps)")
                    st.caption(f"{len(steps)} checkpoints saved for this run.")
            except agent_client.AgentError as exc:
                st.error(str(exc))

# --------------------------------------------------------------------------- ask the Google ADK agent
ASSISTANT_EXAMPLES = ["Why does this invoice need review?", "What does the purchase order say for line 1?",
                      "Has this vendor had the same problem before?", "What are the payment terms?"]

if view == "assistant":
    st.caption("Questions about this invoice go to the **Invoice Assistant**, an agent built with **Google ADK**, "
               "over the **A2A** protocol. It looks the answer up with **MCP** tools (the stored audit, the ERP "
               "records, the vendor's history and the invoice text) and cannot change anything.")
    with st.form(key=f"assistant-form-{invoice_id}", clear_on_submit=True):
        question = st.text_input("Question", placeholder=ASSISTANT_EXAMPLES[0])
        sent = st.form_submit_button("Ask the ADK agent", icon=":material/smart_toy:")
    st.caption("Try: " + " · ".join(ASSISTANT_EXAMPLES))
    history_key = f"assistant-{invoice_id}"
    if sent and question.strip():
        with st.spinner("The Invoice Assistant is looking it up over MCP…"):
            try:
                reply = agent_client.ask_assistant(invoice_id, question.strip())
                st.session_state.setdefault(history_key, []).insert(0, {"question": question.strip(), **reply})
            except agent_client.AgentError as exc:
                st.error(str(exc))
    for item in st.session_state.get(history_key, [])[:5]:
        st.markdown(f"**{item['question']}**")
        if item.get("blocked"):
            st.warning((item.get("guardrail") or {}).get("message") or "The guardrails stopped this question.")
            continue
        st.info(item.get("answer") or "No answer.")
        used = ", ".join(item.get("tools") or []) or "none"
        st.caption(f"Answered by the Invoice Assistant (Google ADK, over A2A) in {item.get('seconds', 0):.1f} s. "
                   f"MCP tools used: {used}.")

# --------------------------------------------------------------------------- report
if view == "report":
    if not run:
        st.caption("No report yet.")
    else:
        d1, d2, d3 = st.columns(3)
        d1.download_button("Download JSON report", data=json.dumps(report, indent=2, default=str),
                           file_name=f"{invoice['invoice_number'] or invoice_id}-run-{run['run_id']}.json",
                           mime="application/json", icon=":material/download:")
        html_path = Path(run["report_html_path"] or "")
        csv_path = html_path.with_suffix(".csv")
        if csv_path.is_file():
            d3.download_button("Download CSV of discrepancies", data=csv_path.read_text(encoding="utf-8"),
                               file_name=f"{invoice['invoice_number'] or invoice_id}-run-{run['run_id']}.csv",
                               mime="text/csv", icon=":material/download:")
        if html_path.is_file():
            html = html_path.read_text(encoding="utf-8")
            d2.download_button("Download HTML report", data=html, mime="text/html", icon=":material/download:",
                               file_name=f"{invoice['invoice_number'] or invoice_id}-run-{run['run_id']}.html")
            components.html(html, height=900, scrolling=True)
        else:
            st.caption("The HTML report file is not mounted in this container; the JSON report above is the "
                       "same content from PostgreSQL.")
