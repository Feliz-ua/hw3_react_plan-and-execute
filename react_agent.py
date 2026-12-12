"""
Крок 3. Базовий ReAct-агент у LangGraph (цикл LLM–tools–LLM) для Варіанту 5 (Data Analyst).
"""

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from config import llm
from tools import safe_tools

# Прив'язуємо безпечні інструменти до моделі
llm_with_tools = llm.bind_tools(safe_tools)

# Системний промпт для Data Analyst
SYSTEM_PROMPT = """Ти — AI Data Analyst. Відповідай українською мовою.
Ти маєш доступ до інструментів:
- run_query: SELECT-запити до таблиць 'sales_2026' (колонки: id, month, quarter, revenue, orders, region) та 'products' (id, name, category, price, stock).
- describe_stats: описова статистика (mean, median, std, min, max, sum) для JSON-списку чисел.
- detect_anomalies: виявлення статистичних аномалій методами 'iqr' або 'z-score'.
- linear_forecast: лінійний прогноз на задану кількість періодів уперед.

ЗАВЖДИ отримуй дані через run_query і виконуй розрахунки через відповідні інструменти — ніколи не вигадуй числа й не рахуй вручну.
Відповідай стисло, структуровано й точно. Якщо інструмент повернув помилку, повідом користувача."""


def agent_node(state: MessagesState) -> dict:
    """Вузол агента: викликає LLM із контекстом повідомлень."""
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# Вузол інструментів (prebuilt)
tool_node = ToolNode(safe_tools)

# Побудова графа
react_graph = StateGraph(MessagesState)
react_graph.add_node("agent", agent_node)
react_graph.add_node("tools", tool_node)
react_graph.add_edge(START, "agent")
react_graph.add_conditional_edges(
    "agent",
    tools_condition,
    {"tools": "tools", END: END},
)
react_graph.add_edge("tools", "agent")

# Компіляція без checkpointer (додамо на наступних кроках)
react_agent = react_graph.compile()


if __name__ == "__main__":
    print("✅ ReAct-граф скомпільовано. Вузли:", list(react_graph.nodes))

    test_queries = [
        "Покажи продажі за Q4 2026 року з таблиці sales_2026.",
        "Порахуй описову статистику (середнє, медіану, std) для щомісячної виручки за 2026 рік.",
        "Знайди аномалії у виручці за 2026 рік методом iqr та зроби лінійний прогноз на 3 місяці вперед.",
    ]

    for q in test_queries:
        print(f"\n{'=' * 60}")
        print(f"👤 Запит: {q}")
        result = react_agent.invoke({"messages": [HumanMessage(content=q)]})
        final = result["messages"][-1]
        print(f"🤖 Відповідь:\n{final.content}")
        tool_calls = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        if tool_calls:
            print(f"🔧 Інструменти: {[m.name for m in tool_calls]}")

    print(f"\n{'=' * 60}")
    print("✅ Тестування ReAct-агента завершено.")