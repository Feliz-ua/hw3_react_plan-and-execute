"""
Крок 5. Захисні механізми для ReAct-агента: max_steps, timeout, детекція повторів.
"""

import json
import time
from datetime import datetime, timezone
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from config import logger
from react_agent import SYSTEM_PROMPT, llm_with_tools
from tools import safe_tools

MAX_STEPS = 10
TIMEOUT_SEC = 120  # загальний таймаут на весь цикл


class GuardedState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    start_time: float
    trajectory: list       # JSON-траєкторія
    last_tool_calls: list  # для детекції повторів


def guarded_agent_node(state: GuardedState) -> dict:
    """Агент із захистом від зациклення та перевищення часу."""
    step = state.get("step_count", 0) + 1
    start = state.get("start_time", time.time())
    elapsed = time.time() - start

    # 1. Перевірка ліміту кроків
    if step > MAX_STEPS:
        logger.warning(f"Досягнуто ліміт кроків ({MAX_STEPS})")
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"⚠️ Досягнуто ліміт у {MAX_STEPS} кроків. "
                        "Надаю найкращу відповідь на основі зібраних даних."
                    )
                )
            ],
            "step_count": step,
        }

    # 2. Перевірка таймауту
    if elapsed > TIMEOUT_SEC:
        logger.warning(f"Перевищено таймаут ({TIMEOUT_SEC}с, пройшло {elapsed:.1f}с)")
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"⚠️ Перевищено таймаут ({TIMEOUT_SEC}с). "
                        "Завершую з наявними результатами."
                    )
                )
            ],
            "step_count": step,
        }

    # Виклик LLM
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    t0 = time.time()
    response = llm_with_tools.invoke(messages)
    duration = time.time() - t0

    # 3. Детекція повторів
    current_calls = []
    if response.tool_calls:
        current_calls = [
            (tc["name"], json.dumps(tc["args"], sort_keys=True, ensure_ascii=False))
            for tc in response.tool_calls
        ]
    prev_calls = state.get("last_tool_calls", [])
    if current_calls and current_calls == prev_calls:
        logger.warning("Виявлено повторний виклик інструмента — примусове завершення")
        return {
            "messages": [AIMessage(content="⚠️ Виявлено повторення дій. Завершую цикл.")],
            "step_count": step,
        }

    # Логування кроку в траєкторію
    traj = list(state.get("trajectory", []))
    traj.append(
        {
            "step": step,
            "node": "agent",
            "duration_sec": round(duration, 3),
            "tool_calls": [tc["name"] for tc in (response.tool_calls or [])],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    return {
        "messages": [response],
        "step_count": step,
        "start_time": start if step > 1 else time.time(),
        "trajectory": traj,
        "last_tool_calls": current_calls,
    }


# Побудова захищеного графа
guarded_graph = StateGraph(GuardedState)
guarded_graph.add_node("agent", guarded_agent_node)
guarded_graph.add_node("tools", ToolNode(safe_tools))
guarded_graph.add_edge(START, "agent")
guarded_graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
guarded_graph.add_edge("tools", "agent")

guarded_agent = guarded_graph.compile()


if __name__ == "__main__":
    # Тест 1: нормальне виконання з траєкторією
    result = guarded_agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Порахуй середню виручку за 2026 рік з таблиці sales_2026 "
                        "та спрогнозуй продажі на Q1 2027 (3 місяці)."
                    )
                )
            ],
            "step_count": 0,
            "start_time": time.time(),
            "trajectory": [],
            "last_tool_calls": [],
        }
    )
    print(f"✅ Результат:\n{result['messages'][-1].content}")
    print(f"   Кроків: {result['step_count']}, траєкторія: {len(result['trajectory'])} записів")
    for entry in result["trajectory"]:
        print(f"   - Step {entry['step']}: {entry['duration_sec']}s | tools={entry['tool_calls']}")

    # Тест 2: перевірка спрацювання ліміту MAX_STEPS
    limit_res = guarded_agent.invoke(
        {
            "messages": [HumanMessage(content="Покажи продажі за Q1 2026")],
            "step_count": MAX_STEPS,
            "start_time": time.time(),
            "trajectory": [],
            "last_tool_calls": [],
        }
    )
    print(f"\n🛡️ Тест ліміту кроків: {limit_res['messages'][-1].content}")