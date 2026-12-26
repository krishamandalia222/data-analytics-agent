from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from typing import Any

from google import genai
from google.genai import types

from agent.memory import SessionMemory, TurnRecord
from agent.prompts import build_system_prompt
from agent.schema_loader import load_schema_context
from agent.tools import ToolContext, make_chart, run_python, run_sql


@dataclass
class AgentResult:
    answer: str
    sql_queries: list[str] = field(default_factory=list)
    python_snippets: list[str] = field(default_factory=list)
    chart_ids: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


def _tool_declarations() -> list[types.Tool]:
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="run_sql",
                    description="Execute a read-only SQL SELECT/CTE query against the database.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "query": types.Schema(
                                type=types.Type.STRING,
                                description="A single read-only SQL SELECT or WITH query.",
                            )
                        },
                        required=["query"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="run_python",
                    description=(
                        "Run restricted pandas/numpy code on a stored df_id. "
                        "Assign the final output to `result`."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "df_id": types.Schema(
                                type=types.Type.STRING,
                                description="ID of a DataFrame returned by run_sql or run_python.",
                            ),
                            "code": types.Schema(
                                type=types.Type.STRING,
                                description="Python code using `df`, `pd`, `np`, ending with `result = ...`.",
                            ),
                        },
                        required=["df_id", "code"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="make_chart",
                    description="Build a Plotly chart from a stored df_id.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "df_id": types.Schema(type=types.Type.STRING),
                            "chart_type": types.Schema(
                                type=types.Type.STRING,
                                description="One of: bar, line, scatter, box, histogram.",
                            ),
                            "x": types.Schema(type=types.Type.STRING),
                            "y": types.Schema(type=types.Type.STRING),
                            "color": types.Schema(type=types.Type.STRING),
                            "title": types.Schema(type=types.Type.STRING),
                        },
                        required=["df_id", "chart_type", "x"],
                    ),
                ),
            ]
        )
    ]


class AnalyticsAgent:
    def __init__(
        self,
        ctx: ToolContext,
        memory: SessionMemory | None = None,
        model: str = "gemini-3.5-flash-lite",
        max_steps: int = 6,
    ) -> None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing from environment.")
        self.client = genai.Client(api_key=api_key)
        self.ctx = ctx
        self.memory = memory or SessionMemory()
        self.model = model
        self.max_steps = max_steps
        self.schema_context = load_schema_context(ctx.database_url)

    def _dispatch_tool(self, name: str, args: dict[str, Any], out: AgentResult) -> dict[str, Any]:
        if name == "run_sql":
            query = str(args.get("query", ""))
            res = run_sql(self.ctx, query)
            if res.get("ok"):
                out.sql_queries.append(res["sql_executed"])
            return res

        if name == "run_python":
            df_id = str(args.get("df_id", ""))
            code = str(args.get("code", ""))
            res = run_python(self.ctx, df_id, code)
            if res.get("ok"):
                out.python_snippets.append(code)
            return res

        if name == "make_chart":
            res = make_chart(
                self.ctx,
                df_id=str(args.get("df_id", "")),
                chart_type=str(args.get("chart_type", "bar")),
                x=str(args.get("x", "")),
                y=args.get("y"),
                color=args.get("color"),
                title=str(args.get("title", "")),
            )
            if res.get("ok"):
                out.chart_ids.append(res["chart_id"])
            return res

        return {"ok": False, "error": f"Unknown tool: {name}"}

    def ask(self, question: str) -> AgentResult:
        out = AgentResult(answer="")
        system_instruction = (
            build_system_prompt(self.schema_context)
            + "\n\nRecent session memory:\n"
            + self.memory.format_for_prompt()
        )

        contents: list[types.Content] = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=question)],
            )
        ]

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=_tool_declarations(),
            temperature=0.1,
        )

        for _step in range(self.max_steps):
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )

            candidate = response.candidates[0] if response.candidates else None
            model_content = candidate.content if candidate else None
            if not model_content:
                break

            contents.append(model_content)

            function_calls = [
                part.function_call
                for part in (model_content.parts or [])
                if getattr(part, "function_call", None)
            ]

            if not function_calls:
                text_parts = [
                    part.text for part in (model_content.parts or []) if getattr(part, "text", None)
                ]
                out.answer = "\n".join(text_parts).strip()
                break

            tool_response_parts: list[types.Part] = []
            for fc in function_calls:
                args = dict(fc.args or {})
                result = self._dispatch_tool(fc.name, args, out)
                out.tool_trace.append({"tool": fc.name, "args": args, "result": result})
                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"output": json.dumps(result, default=str)},
                    )
                )

            contents.append(types.Content(role="user", parts=tool_response_parts))

        if not out.answer:
            out.answer = "I reached the maximum number of tool steps without a final summary."

        latest_df_id = None
        for entry in reversed(out.tool_trace):
            res = entry.get("result", {})
            if res.get("result_df_id"):
                latest_df_id = res["result_df_id"]
                break
            if res.get("df_id"):
                latest_df_id = res["df_id"]
                break

        self.memory.add_turn(
            TurnRecord(
                question=question,
                answer_summary=out.answer[:400],
                sql_used=out.sql_queries[-1] if out.sql_queries else None,
                latest_df_id=latest_df_id,
                latest_chart_id=out.chart_ids[-1] if out.chart_ids else None,
            )
        )
        return out