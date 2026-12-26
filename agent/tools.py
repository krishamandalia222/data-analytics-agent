from __future__ import annotations

import ast
from dataclasses import dataclass, field
import uuid
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine, text

from agent.guards import enforce_row_limit, validate_read_only_sql

BLOCKED_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Try,
    ast.With,
    ast.Lambda,
)

BLOCKED_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "help",
}


@dataclass
class ToolContext:
    database_url: str
    max_rows: int = 200
    dataframes: dict[str, pd.DataFrame] = field(default_factory=dict)
    charts: dict[str, go.Figure] = field(default_factory=dict)
    last_sql: str | None = None
    last_python: str | None = None

    def store_df(self, df: pd.DataFrame) -> str:
        df_id = f"df_{uuid.uuid4().hex[:8]}"
        self.dataframes[df_id] = df.copy()
        return df_id

    def get_df(self, df_id: str) -> pd.DataFrame:
        if df_id not in self.dataframes:
            raise KeyError(f"Unknown df_id '{df_id}'. Available: {list(self.dataframes.keys())}")
        return self.dataframes[df_id]


def _validate_python_ast(code: str) -> None:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, BLOCKED_AST_NODES):
            raise ValueError(f"Disallowed Python construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise ValueError(f"Disallowed identifier: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute: {node.attr}")


def run_sql(ctx: ToolContext, query: str) -> dict[str, Any]:
    ok, result = validate_read_only_sql(query)
    if not ok:
        return {"ok": False, "error": result}

    bounded_sql = enforce_row_limit(result, max_rows=ctx.max_rows)
    engine = create_engine(ctx.database_url)

    try:
        with engine.connect() as conn:
            df = pd.read_sql(text(bounded_sql), conn)
    except Exception as exc:
        return {"ok": False, "error": f"SQL execution error: {exc}"}

    df_id = ctx.store_df(df)
    ctx.last_sql = bounded_sql

    return {
        "ok": True,
        "df_id": df_id,
        "sql_executed": bounded_sql,
        "row_count": len(df),
        "columns": list(df.columns),
        "preview_markdown": df.head(15).to_markdown(index=False),
    }


def run_python(ctx: ToolContext, df_id: str, code: str) -> dict[str, Any]:
    try:
        df = ctx.get_df(df_id).copy()
        _validate_python_ast(code)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    safe_builtins = {
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "round": round,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "range": range,
        "float": float,
        "int": int,
        "str": str,
        "bool": bool,
        "dict": dict,
        "list": list,
    }
    env: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "df": df,
        "pd": pd,
        "np": np,
        "result": None,
    }

    try:
        exec(code, env, env)
    except Exception as exc:
        return {"ok": False, "error": f"Python sandbox error: {exc}"}

    ctx.last_python = code
    out = env.get("result")

    if isinstance(out, pd.DataFrame):
        out_df = out.reset_index() if out.index.name is not None or not isinstance(out.index, pd.RangeIndex) else out
        out_id = ctx.store_df(out_df)
        return {
            "ok": True,
            "result_type": "dataframe",
            "result_df_id": out_id,
            "row_count": len(out_df),
            "columns": list(out_df.columns),
            "preview_markdown": out_df.head(20).to_markdown(index=False),
        }

    if isinstance(out, pd.Series):
        out_df = out.reset_index()
        out_id = ctx.store_df(out_df)
        return {
            "ok": True,
            "result_type": "series",
            "result_df_id": out_id,
            "row_count": len(out_df),
            "columns": list(out_df.columns),
            "preview_markdown": out_df.head(20).to_markdown(index=False),
        }

    return {"ok": True, "result_type": "value", "result": out}


def make_chart(
    ctx: ToolContext,
    df_id: str,
    chart_type: str,
    x: str,
    y: str | None = None,
    color: str | None = None,
    title: str = "",
) -> dict[str, Any]:
    try:
        df = ctx.get_df(df_id).copy()
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    # Promote index to column if Plotly expects x/y/color as column names
    needed = [col for col in (x, y, color) if col is not None]
    if any(col not in df.columns for col in needed):
        if df.index.name in needed or not isinstance(df.index, pd.RangeIndex):
            df = df.reset_index()
            if "index" in df.columns and x not in df.columns and df.columns[0] == "index":
                df = df.rename(columns={"index": x})

    chart_type = chart_type.lower().strip()
    try:
        if chart_type == "bar":
            fig = px.bar(df, x=x, y=y, color=color, title=title)
        elif chart_type == "line":
            fig = px.line(df, x=x, y=y, color=color, title=title)
        elif chart_type == "scatter":
            fig = px.scatter(df, x=x, y=y, color=color, title=title)
        elif chart_type == "box":
            fig = px.box(df, x=x, y=y, color=color, title=title)
        elif chart_type == "histogram":
            fig = px.histogram(df, x=x, color=color, title=title)
        else:
            return {"ok": False, "error": f"Unsupported chart_type '{chart_type}'."}
    except Exception as exc:
        return {"ok": False, "error": f"Chart error: {exc}"}

    chart_id = f"chart_{uuid.uuid4().hex[:8]}"
    ctx.charts[chart_id] = fig
    return {"ok": True, "chart_id": chart_id, "chart_type": chart_type, "title": title}