from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TurnRecord:
    question: str
    answer_summary: str
    sql_used: str | None = None
    latest_df_id: str | None = None
    latest_chart_id: str | None = None


@dataclass
class SessionMemory:
    max_turns: int = 5
    turns: list[TurnRecord] = field(default_factory=list)

    def add_turn(self, turn: TurnRecord) -> None:
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def format_for_prompt(self) -> str:
        if not self.turns:
            return "No prior turns in this session."

        lines: list[str] = []
        for idx, t in enumerate(self.turns, start=1):
            lines.append(
                f"Turn {idx}:\n"
                f"  Q: {t.question}\n"
                f"  A: {t.answer_summary}\n"
                f"  SQL: {t.sql_used or 'none'}\n"
                f"  df_id: {t.latest_df_id or 'none'} | chart_id: {t.latest_chart_id or 'none'}"
            )
        return "\n".join(lines)