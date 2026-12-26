# Data Analyst AI Agent

An interactive AI-driven data analytics agent built with Python, SQLAlchemy, pandas, Plotly, Streamlit, and the Google GenAI SDK (`google-genai`). It answers natural-language questions against a SQLite database using read-only SQL, sandboxed Python statistics, interactive charts, and bounded session memory.

## Architecture

- `data/seed_db.py` — Generates `data/sample_analytics.db` (`customers` and `orders` tables, including refunds/cancellations and an injected outlier).
- `agent/schema_loader.py` — Inspects tables, columns, and sample rows to ground SQL generation.
- `agent/guards.py` — Blocks stacked queries, comments-hidden mutations, DDL/DML keywords, and enforces `MAX_SQL_ROWS`.
- `agent/tools.py` — `ToolContext` registry (`df_id` and chart handles), `run_sql`, AST-checked `run_python`, and `make_chart`.
- `agent/prompts.py` — System instructions, grounding rules, and mean-vs-median / caveat guidance.
- `agent/memory.py` — Bounded `SessionMemory` (`TurnRecord`) for multi-turn follow-ups.
- `agent/loop.py` — Tool-calling orchestration loop (`AnalyticsAgent`).
- `app.py` — Streamlit two-pane UI (Chat + Evidence & Charts inspector).
- `tests/eval_questions.py` — Evaluation question suite.

## Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate