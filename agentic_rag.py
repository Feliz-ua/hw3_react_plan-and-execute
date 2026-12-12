"""
Крок 8. Довготривала пам'ять та Agentic RAG з ChromaDB (Варіант 5: Data Analyst).
"""

import json

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from config import llm
from react_agent import SYSTEM_PROMPT
from tools import safe_tools


class ChromaLocalEmbeddings(Embeddings):
    """Адаптер локальних ембедінгів ChromaDB (all-MiniLM-L6-v2) для LangChain без сторонніх API-ключів."""

    def __init__(self) -> None:
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, vec)) for vec in self._ef(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, self._ef([text])[0]))


# ── База знань Data Analyst (10 документів ≥ 8) ──
documents = [
    Document(
        page_content=(
            "Аномалія листопада 2026 (2026-11): різкий стрибок виручки до 315 000 грн "
            "у регіоні Миколаїв спричинений одночасним проведенням акції Black Friday та "
            "закриттям великого корпоративного B2B-контракту на 140 000 грн."
        ),
        metadata={"source": "sales_review_2026", "topic": "anomaly_november"},
    ),
    Document(
        page_content=(
            "Методика виявлення аномалій: для малих часових рядів (12 місяців) стандарт компанії "
            "рекомендує метод IQR (коефіцієнт 1.5), оскільки він стійкий до екстремальних викидів. "
            "Метод Z-score (|z| > 2.0) застосовується як додаткова перевірка."
        ),
        metadata={"source": "analytics_playbook", "topic": "anomaly_methods"},
    ),
    Document(
        page_content=(
            "Правила лінійного прогнозування (OLS): якщо коефіцієнт детермінації R² нижчий за 0.70 "
            "через разові викиди, аналітик повинен попередити про знижену точність лінійної моделі "
            "та окремо оцінити прогноз без аномального місяця."
        ),
        metadata={"source": "forecasting_guide", "topic": "linear_forecast"},
    ),
    Document(
        page_content=(
            "KPI та планові показники: річний план виручки на 2026 рік становив 1 750 000 грн "
            "(факт перевищив план). Цільовий план виручки на Q1 2027 (січень–березень) — 650 000 грн."
        ),
        metadata={"source": "kpi_2026_2027", "topic": "kpi_targets"},
    ),
    Document(
        page_content=(
            "Регіональна стратегія (Миколаїв): Миколаїв є головним операційним хабом компанії "
            "та формує понад 60% річної виручки. У 2027 році планується розширення логістики "
            "у регіонах Одеса, Львів та Дніпро."
        ),
        metadata={"source": "regional_strategy", "topic": "mykolaiv_hub"},
    ),
    Document(
        page_content=(
            "Політика безпеки даних (delete_records): будь-яке видалення записів із таблиць "
            "sales_2026 або products є високоризиковою операцією. Виконання дозволено лише "
            "після явного підтвердження оператора (Human-in-the-Loop) та з обов'язковим WHERE."
        ),
        metadata={"source": "data_governance", "topic": "delete_policy"},
    ),
    Document(
        page_content=(
            "Маржинальність категорій таблиці products: категорія 'Електроніка' має середню "
            "маржу 18% і високий оборот, тоді як категорія 'Меблі' має вищу маржу 32%, "
            "але нижчі залишки на складі."
        ),
        metadata={"source": "product_catalog_2026", "topic": "margins"},
    ),
    Document(
        page_content=(
            "Сезонність Q4: традиційно у листопаді фіксується пік попиту через Black Friday, "
            "а у грудні продажі стабілізуються на рівні на 10–15% вище за жовтень."
        ),
        metadata={"source": "seasonality_report", "topic": "q4_seasonality"},
    ),
    Document(
        page_content=(
            "Стандарти звітності для керівництва: за наявності викидів у даних у звіті "
            "обов'язково наводити медіану поруч із середнім значенням, оскільки середнє "
            "викривлюється аномальними значеннями."
        ),
        metadata={"source": "reporting_standards", "topic": "statistics_reporting"},
    ),
    Document(
        page_content=(
            "Контроль якості даних (sales_2026): усі суми виручки зберігаються у гривнях, "
            "кожен місяць має унікальний запис у форматі YYYY-MM. Перед видаленням дублікатів "
            "або тестових записів обов'язково робити перевірку через run_query."
        ),
        metadata={"source": "data_quality", "topic": "quality_rules"},
    ),
]

# Створюємо векторне сховище ChromaDB із детермінованими ID (без дублювання при перезапуску)
embeddings = ChromaLocalEmbeddings()
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    ids=[f"doc_{i}" for i in range(1, len(documents) + 1)],
    collection_name="analytics_knowledge",
    persist_directory="./chroma_db",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# ── RAG-інструмент ──
class RAGInput(BaseModel):
    """Вхідні дані для пошуку в базі знань компанії."""

    query: str = Field(..., description="Пошуковий запит до корпоративної бази знань", min_length=3)


@tool(args_schema=RAGInput)
def knowledge_search(query: str) -> str:
    """Шукає релевантну інформацію в корпоративній базі знань Data Analyst:
    причини аномалій, методики IQR/Z-score та OLS, KPI 2026–2027, регіональна стратегія,
    маржинальність товарів, політика безпеки delete_records."""
    docs = retriever.invoke(query)
    if not docs:
        return json.dumps({"status": "not_found", "query": query}, ensure_ascii=False)
    results = [
        {
            "content": d.page_content,
            "source": d.metadata.get("source", "?"),
            "topic": d.metadata.get("topic", "?"),
        }
        for d in docs
    ]
    return json.dumps({"status": "ok", "query": query, "results": results}, ensure_ascii=False)


# Розширений набір інструментів із RAG
rag_tools = safe_tools + [knowledge_search]
llm_with_rag_tools = llm.bind_tools(rag_tools)


def rag_agent_node(state: MessagesState) -> dict:
    """Вузол агента з Agentic RAG."""
    messages = state["messages"]
    system = SystemMessage(
        content=(
            SYSTEM_PROMPT
            + "\nТакож ти маєш інструмент knowledge_search для пошуку в корпоративній базі знань "
            "(причини аномалій, KPI 2026–2027, політики прогнозування, регіональна стратегія, "
            "маржинальність, правила безпеки delete_records). Викликай його лише тоді, коли "
            "потрібен бізнес-контекст або правила компанії."
        )
    )
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [system] + messages
    response = llm_with_rag_tools.invoke(messages)
    return {"messages": [response]}


# Побудова RAG-агента
rag_graph = StateGraph(MessagesState)
rag_graph.add_node("agent", rag_agent_node)
rag_graph.add_node("tools", ToolNode(rag_tools))
rag_graph.add_edge(START, "agent")
rag_graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
rag_graph.add_edge("tools", "agent")

rag_agent = rag_graph.compile()


if __name__ == "__main__":
    print(f"✅ ChromaDB: {len(documents)} документів проіндексовано у ./chroma_db.")

    test_rag_queries = [
        "Який цільовий план виручки (KPI) встановлено на Q1 2027 та яку методику виявлення аномалій рекомендує компанія?",
        "Яка політика безпеки діє для видалення записів delete_records?",
        "Знайди аномальний місяць у таблиці sales_2026 методом iqr і поясни з бази знань, чому стався цей стрибок.",
    ]

    for q in test_rag_queries:
        print(f"\n{'=' * 60}")
        print(f"👤 {q}")
        r = rag_agent.invoke({"messages": [HumanMessage(content=q)]})
        print(f"🤖 {r['messages'][-1].content}")
        used = [m.name for m in r["messages"] if isinstance(m, ToolMessage)]
        print(f"🔧 Інструменти: {used}")

    print("\n✅ Agentic RAG працює.")