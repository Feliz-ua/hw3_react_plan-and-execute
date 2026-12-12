"""
Крок 6. Plan-and-Execute агент: planner → executor → replanner (Варіант 5: Data Analyst).
"""

from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import llm, logger
from react_agent import react_agent
from structured_logging import Plan


# ── Стан Plan-and-Execute ──
class PlanExecuteState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str                    # вхідне завдання
    plan: list[str]              # поточний план (список описів кроків)
    completed_steps: list[str]   # результати виконаних кроків
    current_step_idx: int        # індекс поточного кроку
    response: str                # фінальна відповідь
    replan_count: int            # лічильник переплановувань


# ── Structured output для replanner ──
class ReplanDecision(BaseModel):
    """Рішення replanner-а."""

    action: Literal["continue", "replan", "finish"] = Field(
        ...,
        description="continue=виконувати наступний крок, replan=переплановувати, finish=завершити",
    )
    updated_plan: Optional[list[str]] = Field(None, description="Новий план (якщо action='replan')")
    final_answer: Optional[str] = Field(None, description="Фінальна відповідь (якщо action='finish')")
    reasoning: str = Field(
        default="Оцінка прогресу виконання плану.",
        description="Обґрунтування рішення",
    )


# ── Вузли Plan-and-Execute ──
def planner_node(state: PlanExecuteState) -> dict:
    """Генерує структурований план для аналітичної задачі."""
    task = state["task"]
    structured_planner = llm.with_structured_output(Plan, method="function_calling")

    plan_obj = None
    for attempt in range(3):
        plan_obj = structured_planner.invoke(
            f"Ти — AI Data Analyst. Склади чіткий покроковий план (3–6 кроків) для задачі: {task}\n"
            "Доступні таблиці: 'sales_2026' (id, month, quarter, revenue, orders, region) та "
            "'products' (id, name, category, price, stock).\n"
            "Доступні інструменти: run_query, describe_stats, detect_anomalies, linear_forecast.\n"
            "Кожен крок має бути конкретною дією з чітким очікуваним результатом."
        )
        if plan_obj is not None and plan_obj.steps:
            break
        logger.warning(f"Planner: спроба {attempt + 1}/3 — порожня відповідь, повтор...")

    if plan_obj is None or not plan_obj.steps:
        logger.error("Planner: не вдалося згенерувати план, використовуємо fallback")
        return {"plan": [task], "current_step_idx": 0, "completed_steps": [], "replan_count": 0}

    steps = [s.description for s in plan_obj.steps]
    logger.info(f"Planner: створено план із {len(steps)} кроків для '{task[:80]}'")
    return {"plan": steps, "current_step_idx": 0, "completed_steps": [], "replan_count": 0}

    decision = None
    for attempt in range(3):
        try:
            decision = structured_replanner.invoke(
                f"Завдання: {state['task']}\n\n"
                f"Виконані кроки:\n{completed_summary}\n\n"
                f"Залишились кроки:\n{remaining_summary or '(немає)'}\n\n"
                "Вирішуй українською: якщо завдання повністю виконано або кроків не залишилось — "
                "'finish' (обов'язково сформуй структурований final_answer з усіма ключовими числами); "
                "якщо план треба змінити — 'replan' із updated_plan; якщо йдемо за планом — 'continue'."
            )
            if decision is not None:
                break
        except Exception as exc:
            logger.warning(f"Replanner: спроба {attempt + 1}/3 — помилка парсингу: {exc}")

def executor_node(state: PlanExecuteState) -> dict:
    """Виконує поточний крок плану за допомогою ReAct-агента."""
    idx = state["current_step_idx"]
    plan = state["plan"]

    if idx >= len(plan):
        return {"response": "Усі кроки плану виконано."}

    step_desc = plan[idx]
    context = ""
    if state["completed_steps"]:
        context = "\nПопередні результати:\n" + "\n".join(
            f"- Крок {i + 1}: {r}" for i, r in enumerate(state["completed_steps"])
        )

    prompt = (
        f"Виконай наступний крок: {step_desc}\n"
        f"Це крок {idx + 1} з {len(plan)} загального плану.{context}\n"
        "Використовуй інструменти за потребою. Поверни точний і стислий результат із числами."
    )

    result = react_agent.invoke({"messages": [HumanMessage(content=prompt)]})
    step_result = result["messages"][-1].content
    logger.info(f"Executor: крок {idx + 1}/{len(plan)} — {step_result[:100]}...")

    completed = list(state["completed_steps"]) + [step_result]
    return {"completed_steps": completed, "current_step_idx": idx + 1}


def replanner_node(state: PlanExecuteState) -> dict:
    """Оцінює прогрес і вирішує: продовжити, переплановувати чи завершити."""
    structured_replanner = llm.with_structured_output(ReplanDecision, method="function_calling")

    completed_summary = "\n".join(
        f"Крок {i + 1}: {r}" for i, r in enumerate(state["completed_steps"])
    )
    remaining = state["plan"][state["current_step_idx"] :]
    remaining_summary = "\n".join(
        f"Крок {i}: {s}" for i, s in enumerate(remaining, state["current_step_idx"] + 1)
    )

    decision = None
    for attempt in range(3):
        decision = structured_replanner.invoke(
            f"Завдання: {state['task']}\n\n"
            f"Виконані кроки:\n{completed_summary}\n\n"
            f"Залишились кроки:\n{remaining_summary or '(немає)'}\n\n"
            "Вирішуй українською: якщо завдання повністю виконано або кроків не залишилось — "
            "'finish' (обов'язково сформуй структурований final_answer з усіма ключовими числами); "
            "якщо план треба змінити — 'replan' із updated_plan; якщо йдемо за планом — 'continue'."
        )
        if decision is not None:
            break
        logger.warning(f"Replanner: спроба {attempt + 1}/3 — порожня відповідь, повтор...")

    if decision is None:
        if remaining:
            return {}
        return {"response": completed_summary or "Завдання виконано."}

    logger.info(f"Replanner: {decision.action} — {decision.reasoning[:80]}...")

    if decision.action == "finish":
        return {"response": decision.final_answer or completed_summary}
    if decision.action == "replan" and decision.updated_plan:
        return {
            "plan": decision.updated_plan,
            "current_step_idx": 0,
            "completed_steps": state["completed_steps"],
            "replan_count": state.get("replan_count", 0) + 1,
        }
    if not remaining:
        return {"response": decision.final_answer or completed_summary}
    
        decision = None
    for attempt in range(3):
        try:
            decision = structured_replanner.invoke(
                f"Завдання: {state['task']}\n\n"
                f"Виконані кроки:\n{completed_summary}\n\n"
                f"Залишились кроки:\n{remaining_summary or '(немає)'}\n\n"
                "Вирішуй українською: якщо завдання повністю виконано або кроків не залишилось — "
                "'finish' (обов'язково сформуй структурований final_answer з усіма ключовими числами); "
                "якщо план треба змінити — 'replan' із updated_plan; якщо йдемо за планом — 'continue'."
            )
            if decision is not None:
                break
        except Exception as exc:
            logger.warning(f"Replanner: спроба {attempt + 1}/3 — помилка парсингу: {exc}")
            
    return {}


# ── Збірка графа та маршрутизація ──
def should_continue(state: PlanExecuteState) -> str:
    """Визначає наступний вузол після replanner."""
    if state.get("response"):
        return "finish"
    if state.get("replan_count", 0) > 3:
        return "finish"  # захист від нескінченного переплановування
    if state["current_step_idx"] >= len(state["plan"]):
        return "finish"
    return "execute"


pe_graph = StateGraph(PlanExecuteState)
pe_graph.add_node("planner", planner_node)
pe_graph.add_node("executor", executor_node)
pe_graph.add_node("replanner", replanner_node)

pe_graph.add_edge(START, "planner")
pe_graph.add_edge("planner", "executor")
pe_graph.add_edge("executor", "replanner")
pe_graph.add_conditional_edges(
    "replanner",
    should_continue,
    {"execute": "executor", "finish": END},
)

pe_agent = pe_graph.compile()


if __name__ == "__main__":
    print("✅ Plan-and-Execute граф скомпільовано.")

    result = pe_agent.invoke(
        {
            "task": (
                "Проаналізуй продажі за 2026 рік з таблиці sales_2026: "
                "отримай помісячну виручку, порахуй описову статистику, "
                "вияви аномалії методом iqr та побудуй лінійний прогноз на Q1 2027 (3 місяці)."
            ),
            "messages": [],
            "plan": [],
            "completed_steps": [],
            "current_step_idx": 0,
            "response": "",
            "replan_count": 0,
        }
    )

    print(f"\n📋 Фінальна відповідь:\n{result.get('response', 'N/A')}")
    print(f"\n   Виконано кроків: {len(result.get('completed_steps', []))}")
    print(f"   Переплановувань: {result.get('replan_count', 0)}")