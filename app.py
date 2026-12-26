import os
from dotenv import load_dotenv
import streamlit as st

from agent.loop import AnalyticsAgent
from agent.memory import SessionMemory
from agent.tools import ToolContext

load_dotenv()

st.set_page_config(page_title="Data Analyst AI Agent", layout="wide")
st.title("Data Analyst AI Agent")
st.caption("Ask plain-language questions; inspect the SQL, Python analysis, and Plotly charts.")

with st.sidebar:
    st.subheader("Settings")
    model_name = st.text_input(
        "Model",
        value=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    )
    db_url = st.text_input(
        "Database URL",
        value=os.getenv("DATABASE_URL", "sqlite:///data/sample_analytics.db"),
    )
    max_rows = int(os.getenv("MAX_SQL_ROWS", "200"))

    if st.button("Reset Session"):
        st.session_state.clear()
        st.rerun()

if "ctx" not in st.session_state or st.session_state.get("db_url") != db_url:
    st.session_state.ctx = ToolContext(database_url=db_url, max_rows=max_rows)
    st.session_state.memory = SessionMemory(max_turns=5)
    st.session_state.db_url = db_url
    st.session_state.messages = []

agent = AnalyticsAgent(
    ctx=st.session_state.ctx,
    memory=st.session_state.memory,
    model=model_name,
)

left_col, right_col = st.columns([1.15, 1.0])

with left_col:
    st.subheader("Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about revenue, regions, refunds, or outliers...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("Querying, analyzing, and interpreting..."):
            result = agent.ask(prompt)

        st.session_state.messages.append({
            "role": "assistant",
            "content": result.answer,
            "sql": result.sql_queries,
            "python": result.python_snippets,
            "charts": result.chart_ids,
        })
        st.rerun()

with right_col:
    st.subheader("Evidence & Charts")
    last_assistant = next(
        (m for m in reversed(st.session_state.messages) if m["role"] == "assistant"),
        None,
    )
    if not last_assistant:
        st.info("Run a question on the left to inspect generated SQL, Python code, and charts.")
    else:
        for cid in last_assistant.get("charts", []):
            fig = st.session_state.ctx.charts.get(cid)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)

        if last_assistant.get("sql"):
            st.markdown("**SQL Queries**")
            for q in last_assistant["sql"]:
                st.code(q, language="sql")

        if last_assistant.get("python"):
            st.markdown("**Python Sandbox Code**")
            for code in last_assistant["python"]:
                st.code(code, language="python")