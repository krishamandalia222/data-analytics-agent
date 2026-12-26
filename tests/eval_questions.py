import os
from dotenv import load_dotenv

from agent.loop import AnalyticsAgent
from agent.memory import SessionMemory
from agent.tools import ToolContext

EVAL_QUESTIONS = [
    "What is total completed order revenue?",
    "Which region generated the highest completed order revenue?",
    "How does average order amount compare to median order amount for completed orders?",
    "Are there any extreme outliers in the orders table?",
    "What percentage of orders are refunded or cancelled?",
    "Which customer segment (Retail, SMB, Enterprise) has the highest total spend?",
    "What is the monthly completed revenue trend in 2026?",
    "Which top 5 customers spent the most on completed orders?",
    "How many customers have zero completed orders?",
    "Compare refund rates across regions.",
    "Which region has the highest median order value?",
    "Show a bar chart of completed revenue by segment.",
    "Show a line chart of daily or monthly order revenue.",
    "What is the revenue share of the single largest order?",
    "For Enterprise customers, what is the average order size?",
    "Now break completed revenue down by region and status.",
]


def main() -> None:
    load_dotenv()
    db_url = os.environ["DATABASE_URL"]
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    ctx = ToolContext(database_url=db_url, max_rows=200)
    memory = SessionMemory(max_turns=5)
    agent = AnalyticsAgent(ctx=ctx, memory=memory, model=model)

    for i, q in enumerate(EVAL_QUESTIONS, start=1):
        res = agent.ask(q)
        tools_used = [t["tool"] for t in res.tool_trace]
        print(f"[{i:02d}] Q: {q}")
        print(f"     Tools: {tools_used} | Charts: {len(res.chart_ids)}")
        print(f"     Answer: {res.answer.splitlines()[0] if res.answer else ''}\n")


if __name__ == "__main__":
    main()