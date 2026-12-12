"""
Крок 9. Human-in-the-Loop (interrupt_before / resume) для ризикового інструмента delete_records.
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from config import llm
from react_agent import SYSTEM_PROMPT
from tools import MOCK_DB, delete_records, reset_mock_db, safe_tools

# Усі інструменти, включно з ризиковим delete_records
hitl_tools = safe_tools + [delete_records]
llm_with_hitl_tools = llm.bind_tools(hitl_tools)


def hitl_agent_node(state: MessagesState) -> dict:
    """Вузол агента з HITL-інструментами."""
    messages = state["messages"]
    system = SystemMessage(
        content=(
            SYSTEM_PROMPT
            + "\nТакож ти маєш інструмент delete_records для видалення записів із таблиць. "
            "Це РИЗИКОВА операція — перед її виконанням система автоматично запитає "
            "підтвердження оператора. Якщо оператор відхилив операцію, коректно повідом про це."
        )
    )
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [system] + messages
    response = llm_with_hitl_tools.invoke(messages)
    return {"messages": [response]}


def is_risky_tool(state: MessagesState) -> str:
    """Маршрутизація: якщо викликано delete_records -> risky_tools, інакше safe_tools або END."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        for tc in last.tool_calls:
            if tc["name"] == "delete_records":
                return "risky"
        return "safe_tools"
    return END


# Побудова HITL-графа
hitl_graph = StateGraph(MessagesState)
hitl_graph.add_node("agent", hitl_agent_node)
hitl_graph.add_node("safe_tools", ToolNode(safe_tools))
hitl_graph.add_node("risky_tools", ToolNode([delete_records]))

hitl_graph.add_edge(START, "agent")
hitl_graph.add_conditional_edges(
    "agent",
    is_risky_tool,
    {"safe_tools": "safe_tools", "risky": "risky_tools", END: END},
)
hitl_graph.add_edge("safe_tools", "agent")
hitl_graph.add_edge("risky_tools", "agent")


def run_hitl_scenario(thread_id: str, approval: bool) -> None:
    """Запускає один HITL-сценарій: призупинка перед delete_records та затвердження/відхилення."""
    reset_mock_db()
    rows_before = len(MOCK_DB["sales_2026"])

    with SqliteSaver.from_conn_string("agent_state.db") as checkpointer:
        hitl_agent = hitl_graph.compile(
            checkpointer=checkpointer,
            interrupt_before=["risky_tools"],
        )
        config = {"configurable": {"thread_id": thread_id}}

        print("=" * 60)
        print(f"📌 Сценарій ({thread_id}) | approval={approval} | рядків до: {rows_before}")
        hitl_agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content="Видали аномальний запис за листопад (month = '2026-11') із таблиці sales_2026."
                    )
                ]
            },
            config=config,
        )

        # Перевіряємо точку призупинки (interrupt)
        snapshot = hitl_agent.get_state(config)
        print("⏸️  Виконання призупинено (interrupt_before='risky_tools')")
        print(f"   Наступний вузол: {snapshot.next}")

        pending = snapshot.values["messages"][-1]
        if hasattr(pending, "tool_calls") and pending.tool_calls:
            for tc in pending.tool_calls:
                print(f"   🔧 Інструмент: {tc['name']}")
                print(f"   📝 Аргументи: {json.dumps(tc['args'], ensure_ascii=False)}")

        print(f"\n{'✅ Оператор затвердив' if approval else '❌ Оператор відхилив'} операцію.")

        if approval:
            # Продовжуємо виконання (None = без нових повідомлень)
            result = hitl_agent.invoke(None, config=config)
        else:
            # Відхилення: записуємо ToolMessage від імені risky_tools, щоб delete_records НЕ виконався
            hitl_agent.update_state(
                config,
                {
                    "messages": [
                        ToolMessage(
                            content="Операцію видалення відхилено оператором.",
                            tool_call_id=pending.tool_calls[0]["id"],
                        )
                    ]
                },
                as_node="risky_tools",
            )
            result = hitl_agent.invoke(None, config=config)

        rows_after = len(MOCK_DB["sales_2026"])
        print(f"\n🤖 {result['messages'][-1].content}")
        print(f"📊 Рядків у sales_2026 після операції: {rows_after} (було {rows_before})")


def demo_hitl() -> None:
    """Демонстрація обох гілок Human-in-the-Loop: відхилення та затвердження."""
    run_hitl_scenario(thread_id="hitl-reject-001", approval=False)
    run_hitl_scenario(thread_id="hitl-approve-001", approval=True)
    reset_mock_db()
    print("\n✅ Демонстрація HITL завершена.")


if __name__ == "__main__":
    demo_hitl()