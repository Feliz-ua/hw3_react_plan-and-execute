"""
Крок 7. File-based Checkpointer (SqliteSaver у agent_state.db) та відновлення по thread_id.
"""

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from plan_execute import pe_graph
from react_agent import react_graph

DB_PATH = "agent_state.db"


def demo_checkpointer() -> None:
    """Демонстрація checkpointer: запуск, збереження стану, симуляція перезапуску й відновлення."""
    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        # Компілюємо ReAct-граф і Plan-and-Execute граф із file-based checkpointer
        persistent_agent = react_graph.compile(checkpointer=checkpointer)
        _persistent_pe = pe_graph.compile(checkpointer=checkpointer)
        print(f"✅ Графи скомпільовано з SqliteSaver ({DB_PATH}).")

        thread_id = "analyst-thread-001"
        config = {"configurable": {"thread_id": thread_id}}

        # 1) Перший запит — стан зберігається у SQLite
        print("=" * 60)
        print("📌 Запит 1: задаємо контекст аналітика")
        result1 = persistent_agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content="Мене звати Євген, мій цільовий регіон для аналізу — Миколаїв. Запам'ятай це."
                    )
                ]
            },
            config=config,
        )
        print(f"🤖 {result1['messages'][-1].content}")

        # 2) Другий запит — агент має доступ до попереднього контексту
        print("\n📌 Запит 2: перевіряємо, що контекст збережено")
        result2 = persistent_agent.invoke(
            {"messages": [HumanMessage(content="Як мене звати і який мій цільовий регіон?")]},
            config=config,
        )
        print(f"🤖 {result2['messages'][-1].content}")

        # 3) Знімок стану з checkpointer
        snapshot = persistent_agent.get_state(config)
        print("\n📊 Стан checkpointer:")
        print(f"   Thread: {thread_id}")
        print(f"   Кількість повідомлень: {len(snapshot.values.get('messages', []))}")
        print(f"   Конфігурація: {snapshot.config}")

        # 4) Симуляція перезапуску: новий екземпляр агента з тим самим checkpointer і thread_id
        print("\n🔄 Симуляція відновлення (новий екземпляр агента)...")
        restored_agent = react_graph.compile(checkpointer=checkpointer)
        result3 = restored_agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            "Нагадай, як мене звати, і покажи загальну суму виручки "
                            "за 2026 рік (sales_2026) саме для мого цільового регіону."
                        )
                    )
                ]
            },
            config=config,
        )
        print(f"🤖 {result3['messages'][-1].content}")

    print("\n✅ Демонстрація checkpointer завершена.")


if __name__ == "__main__":
    demo_checkpointer()