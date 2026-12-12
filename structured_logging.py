"""
Крок 4. Structured outputs (PlanStep, Plan) та JSON-логування траєкторії (TrajectoryLogger).
"""

import json
import time
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from config import llm, logger


# ── Structured output для планування ──
class PlanStep(BaseModel):
    """Один крок плану."""

    step_id: int = Field(..., description="Номер кроку (починаючи з 1)")
    description: str = Field(..., description="Опис дії", max_length=500)
    tool_name: Optional[str] = Field(
        None,
        description="Назва інструмента (run_query, describe_stats, detect_anomalies, linear_forecast, delete_records) або None",
    )


class Plan(BaseModel):
    """Структурований план виконання задачі."""

    goal: str = Field(..., description="Мета задачі")
    steps: list[PlanStep] = Field(..., description="Список кроків", min_length=1, max_length=15)
    reasoning: str = Field(..., description="Обґрунтування плану")


# ── JSON-логування траєкторії ──
class TrajectoryLogger:
    """Зберігає повну траєкторію виконання агента у JSON."""

    def __init__(self, log_path: str = "trajectory.json"):
        self.log_path = log_path
        self.entries: list[dict] = []

    def log_step(
        self,
        step_num: int,
        node: str,
        input_summary: str,
        output_summary: str,
        duration_sec: float,
        tool_name: Optional[str] = None,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step_num,
            "node": node,
            "tool": tool_name,
            "input": input_summary[:500],
            "output": output_summary[:500],
            "duration_sec": round(duration_sec, 3),
        }
        self.entries.append(entry)
        logger.info(f"Step {step_num} | {node} | {duration_sec:.2f}s | tool={tool_name}")

    def save(self) -> None:
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)
        logger.info(f"Траєкторію збережено у {self.log_path} ({len(self.entries)} записів)")

    def summary(self) -> dict:
        total_time = sum(e["duration_sec"] for e in self.entries)
        tools_used = [e["tool"] for e in self.entries if e["tool"]]
        return {
            "total_steps": len(self.entries),
            "total_time_sec": round(total_time, 3),
            "tools_used": tools_used,
            "unique_tools": list(set(tools_used)),
        }


if __name__ == "__main__":
    structured_llm = llm.with_structured_output(Plan, method="function_calling")
    traj = TrajectoryLogger("trajectory.json")

    prompt = (
        "Ти — AI Data Analyst. Доступні інструменти: run_query, describe_stats, "
        "detect_anomalies, linear_forecast. Склади структурований план, щоб проаналізувати "
        "продажі за 2026 рік (таблиця sales_2026): порахувати базову статистику, знайти "
        "аномальні місяці та зробити прогноз на Q1 2027."
    )

    t0 = time.perf_counter()
    test_plan = structured_llm.invoke(prompt)
    dt = time.perf_counter() - t0

    traj.log_step(
        step_num=1,
        node="planner",
        input_summary=prompt,
        output_summary=test_plan.model_dump_json(),
        duration_sec=dt,
        tool_name=None,
    )
    traj.save()

    print(f"✅ Structured output працює. Мета: {test_plan.goal}")
    print(f"📝 Обґрунтування: {test_plan.reasoning}")
    for s in test_plan.steps:
        print(f"   Крок {s.step_id}: {s.description} (tool: {s.tool_name})")
    print("📊 Summary логу:", traj.summary())