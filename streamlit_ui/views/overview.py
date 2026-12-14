"""Overview: how many invoices were processed and which ones need a human."""
import pandas as pd
import streamlit as st

from ui import agent_client, db
from ui.components import money, outcome_label

st.title("Invoice audit overview")
st.caption("New invoices are picked up automatically from the incoming folder and audited against the ERP.")

try:
    counts = db.outcome_counts()
except Exception as exc:  # noqa: BLE001 - show the problem instead of a stack trace
    st.error(f"Cannot read the audit database: {exc}")
    st.stop()

total = sum(counts.values())
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Invoices processed", total)
c2.metric("Approved", counts.get("approve", 0))
c3.metric("Need review", counts.get("review", 0))
c4.metric("Rejected", counts.get("reject", 0))
c5.metric("Failed / in progress", counts.get("failed", 0) + counts.get("processing", 0))

with st.expander("Upload invoices", expanded=total == 0):
    files = st.file_uploader("PDF, DOCX or image invoices", accept_multiple_files=True,
                             type=["pdf", "docx", "png", "jpg", "jpeg", "tif", "tiff"])
    if files and st.button("Send for audit", type="primary"):
        for f in files:
            try:
                st.success(f"{agent_client.upload(f.name, f.getvalue())['saved']} added to the incoming folder.")
            except agent_client.AgentError as exc:
                st.error(f"{f.name}: {exc}")
        st.caption("Each invoice is audited within a few seconds; refresh the page to see it.")

if total == 0:
    st.info("No invoices yet. Drop PDF, DOCX or PNG invoices into the `data/incoming` folder; "
            "they appear here within a few seconds.")
    st.stop()


def table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Invoice": r["invoice_number"] or r["file_name"],
        "Vendor": " ".join(x for x in (r["vendor_id"], f"({r['vendor_name']})" if r["vendor_name"] else "") if x),
        "Total": money(r["total_amount"], r["currency"]),
        "Outcome": outcome_label(r),
        "Received": r["detected_at"],
    } for r in rows])


attention = [r for r in db.list_invoices(outcomes=["review", "reject", "failed"], limit=50)]
st.subheader(f"Needs your attention ({len(attention)})")
if attention:
    event = st.dataframe(table(attention), hide_index=True, on_select="rerun",
                         selection_mode="single-row", key="attention_table",
                         column_config={"Received": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm")})
    st.caption("Select a row to open the invoice.")
    if event.selection.rows:
        st.session_state["invoice_id"] = str(attention[event.selection.rows[0]]["invoice_id"])
        st.switch_page("views/invoices.py")
else:
    st.success("Nothing needs review right now.")

st.subheader("Recently received")
recent = db.list_invoices(limit=10)
st.dataframe(table(recent), hide_index=True,
             column_config={"Received": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm")})
