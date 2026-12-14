"""AI Invoice Auditor - human-in-the-loop dashboard (Streamlit, container port 8501).

Reads the `audit` schema directly (read-only session) and calls the agent at
http://agent:8000 for every change: corrections, re-validation, questions,
re-indexing. It never writes to PostgreSQL and never reads the erp schema.

Run locally:  streamlit run app.py
"""
import streamlit as st

from ui import agent_client

st.set_page_config(page_title="AI Invoice Auditor", page_icon=":material/receipt_long:", layout="wide")

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/invoices.py", title="Invoices", icon=":material/receipt_long:"),
    st.Page("views/ask.py", title="Ask a question", icon=":material/forum:"),
    st.Page("views/system.py", title="System", icon=":material/settings:"),
]
navigation = st.navigation(pages)

with st.sidebar:
    st.markdown("### AI Invoice Auditor")
    st.text_input("Your name (recorded with corrections)", key="auditor", placeholder="e.g. Anita Rao")
    status = agent_client.health().get("status")
    if status == "ok":
        st.caption(":green[●] Agent online")
    elif status == "degraded":
        st.caption(":orange[●] Agent degraded, see System")
    else:
        st.caption(":red[●] Agent unreachable, see System")

navigation.run()
