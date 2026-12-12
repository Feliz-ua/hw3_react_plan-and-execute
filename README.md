# AI Data Analyst Agent: ReAct & Plan-and-Execute на LangGraph (Варіант 5)

## 1. Опис проєкту
У цьому проєкті побудовано модульну агентну систему **AI Data Analyst** на базі **LangGraph** та **LangChain** для аналітики продажів за **2026 рік** і прогнозування на **Q1 2027** (із цільовим операційним хабом у м. Миколаїв). Агент працює через **OpenRouter API** (`ChatOpenRouter`, модель `openai/gpt-4o-mini`) та реалізує повний стек production-патернів: базовий і захищений **ReAct** (`max_steps`, `timeout`, детекція повторів), **Plan-and-Execute** (`planner → executor → replanner`) зі structured outputs (`Plan`, `ReplanDecision`), file-based checkpointer **SqliteSaver** (`agent_state.db`), **Agentic RAG** на **ChromaDB** (10 корпоративних документів із локальними ембедінгами `all-MiniLM-L6-v2`), **Human-in-the-Loop** (`interrupt_before=["risky_tools"]`) для ризикової операції видалення записів, JSON-логування траєкторії (`TrajectoryLogger`) та набір із **22 інтеграційних і юніт-тестів (`pytest`)**.

## 2. Доменна задача
- **Домен:** бізнес-аналітика продажів за 2026 рік (таблиці `sales_2026` та `products`, цільовий регіон — м. Миколаїв) і короткострокове прогнозування виручки на Q1 2027.
- **Що вирішує агент:** виконує SQL-подібні вибірки та агрегації по таблицях продажів і товарів; розраховує описову статистику (сума, середнє, медіана, стандартне відхилення, min/max); виявляє статистичні аномалії у виручці методами IQR та Z-score; будує лінійний OLS-прогноз на майбутні періоди; підтягує корпоративні правила, KPI та пояснення аномалій із векторної бази знань ChromaDB; безпечно виконує видалення записів лише після підтвердження оператора (HITL).
- **Інструменти (tools):**
  - `run_query` — виконує SELECT-запити до mock-таблиць `sales_2026` (`id`, `month`, `quarter`, `revenue`, `orders`, `region`) та `products` (`id`, `name`, `category`, `price`, `stock`) із фільтрацією `where_clause` (захист від SQL-ін'єкцій) та агрегаціями (`none`, `sum`, `avg`, `min`, `max`, `count`).
  - `describe_stats` — обчислює описову статистику (`count`, `sum`, `mean`, `median`, `std`, `min`, `max`) для JSON-списку чисел (мінімум 2 значення).
  - `detect_anomalies` — виявляє статистичні викиди у числовому ряді (мінімум 4 точки) методами `iqr` (правило `1.5 * IQR`) або `z-score` (`|z| > 2.0`), із перевіркою на `NaN`/`Inf`.
  - `linear_forecast` — будує лінійний прогноз методом найменших квадратів (OLS) на `1–24` періоди уперед із розрахунком `slope_per_period`, `intercept` та `r_squared`.
  - `delete_records` *(ризиковий інструмент, HITL)* — видаляє записи з таблиці за обов'язковою непорожньою умовою `where_clause` (видалення всієї таблиці заблоковано на рівні Pydantic-валідатора).
  - `knowledge_search` *(Agentic RAG)* — семантичний пошук у корпоративній базі знань ChromaDB (KPI 2026–2027, методики IQR/OLS, регіональна стратегія по Миколаєву, політика безпеки `delete_records`).

Усі інструменти повертають стандартизований JSON-рядок: `{"status": "ok", "data": ...}` або `{"status": "error", "error": ...}`.

## 3. Архітектура
Система використовує **OpenRouter API** через `ChatOpenRouter` (`langchain-openrouter`, `temperature=0.1`) у `config.py` і структурована у вигляді незалежних модулів LangGraph:

- **Базовий ReAct (`react_agent.py`)** — граф `StateGraph(MessagesState)` із вузлами `agent` та `ToolNode(safe_tools)` і циклом через `tools_condition`.
- **Захищений ReAct (`guarded_react.py`)** — розширений `GuardedState` із трьома рівнями захисту:
  - `MAX_STEPS = 10` — жорсткий ліміт ітерацій агента;
  - `TIMEOUT_SEC = 120` — контроль загального часу виконання;
  - детекція повторів (`last_tool_calls`) — примусове завершення при ідентичному повторному виклику інструмента з тими самими аргументами.
- **Plan-and-Execute (`plan_execute.py`)** — граф `StateGraph(PlanExecuteState)` із трьома вузлами:
  - `planner` — генерує типізований `Plan` (`with_structured_output(..., method="function_calling")`) із retry-логікою;
  - `executor` — ізольовано виконує поточний крок плану за допомогою `react_agent`;
  - `replanner` — оцінює прогрес і повертає `ReplanDecision` (`continue` / `replan` / `finish`), маршрутизація через `should_continue` із лімітом `replan_count <= 3`.
- **Checkpointer (`checkpointer_demo.py`)** — file-based `SqliteSaver.from_conn_string("agent_state.db")` у контекстному менеджері `with`, збереження історії по `thread_id`, інспекція через `get_state()` та відновлення у новому екземплярі графа.
- **Agentic RAG (`agentic_rag.py`)** — векторне сховище ChromaDB (`./chroma_db`, колекція `analytics_knowledge`, 10 документів, локальні ембедінги `DefaultEmbeddingFunction` / `all-MiniLM-L6-v2` без додаткових API-ключів); агент самостійно вирішує, коли викликати `knowledge_search`.
- **Human-in-the-Loop (`hitl_demo.py`)** — розділення інструментів на вузли `safe_tools` і `risky_tools` (`delete_records`) із `interrupt_before=["risky_tools"]` та `SqliteSaver`; підтримує як затвердження (`invoke(None, config)`), так і відхилення (`update_state(..., as_node="risky_tools")` без виконання видалення).
- **JSON-логування (`structured_logging.py`)** — клас `TrajectoryLogger` фіксує кроки, вузли, інструменти й тривалість у `trajectory.json`.

## 4. Інструкція запуску
1. Клонувати репозиторій:
   ```bash
   git clone https://github.com/Feliz-ua/hw3_react_plan-and-execute.git
   ```
2. Перейти в директорію:
   ```bash
   cd hw3_react_plan-and-execute
   ```
3. Створити та активувати віртуальне середовище і встановити залежності:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Налаштувати API-ключ у файлі `.env` (у корені проєкту):
   ```env
   OPENROUTER_API_KEY=ваш_ключ_openrouter
   OPENROUTER_MODEL=openai/gpt-4o-mini
   ```
5. Послідовно запустити перевірки всіх модулів та інтеграційні тести:
   ```bash
   python config.py              # Крок 1: перевірка OpenRouter
   python tools.py               # Крок 2: 5 інструментів і Pydantic-схеми
   python react_agent.py         # Крок 3: базовий ReAct-агент
   python structured_logging.py  # Крок 4: Structured outputs (Plan) + trajectory.json
   python guarded_react.py       # Крок 5: max_steps, timeout, детекція повторів
   python plan_execute.py        # Крок 6: Plan-and-Execute (аналіз 2026 + прогноз Q1 2027)
   python checkpointer_demo.py   # Крок 7: SqliteSaver (agent_state.db) + відновлення
   python agentic_rag.py         # Крок 8: Agentic RAG із ChromaDB (10 документів)
   python hitl_demo.py           # Крок 9: HITL (відхилення та затвердження delete_records)
   pytest -v test_agents.py      # Крок 10: 22 офлайн-тести
   ```

## 5. Результати тестування
Підсумкова таблиця перевірених сценаріїв і тестів:

| Компонент / Сценарій | Файл | Кроків / Тестів | Використані інструменти / Механізми | Результат |
|---|---|---|---|---|
| ReAct (3 запити по `sales_2026`) | `react_agent.py` | 3 запити | `run_query`, `describe_stats`, `detect_anomalies`, `linear_forecast` | ✅ Точні числа, без галюцинацій |
| Structured output + логування | `structured_logging.py` | 1 план (4 кроки) | `Plan`, `TrajectoryLogger` → `trajectory.json` | ✅ Валідний 4-кроковий план |
| Guarded ReAct + тест ліміту | `guarded_react.py` | 7 кроків + guard | `run_query` × 5, `linear_forecast` × 1, `MAX_STEPS` | ✅ Захист спрацював коректно |
| Plan-and-Execute (2026 → Q1 2027) | `plan_execute.py` | 4 кроки, 0 replan | `planner` → `executor` × 4 → `replanner` | ✅ Повний звіт і точний прогноз |
| SqliteSaver + відновлення | `checkpointer_demo.py` | 3 запити + restart | `agent_state.db`, `thread_id="analyst-thread-001"` | ✅ Згадав Миколаїв (`1,110,000 грн`) |
| Agentic RAG (ChromaDB) | `agentic_rag.py` | 3 запити, 10 док. | `knowledge_search`, `run_query`, `detect_anomalies` | ✅ Автономна комбінація RAG + tools |
| HITL (`delete_records`) | `hitl_demo.py` | 2 сценарії | `interrupt_before=["risky_tools"]` (reject / approve) | ✅ Reject: 12→12; Approve: 12→11 |
| Інтеграційні та юніт-тести | `test_agents.py` | **22 тести** | Pydantic, tools, guards, ChromaDB, `SqliteSaver`, HITL | ✅ **22 passed in 2.98s (100%)** |

## 6. Аналіз результатів

**Чи правильно агент обирав tools?**
У всіх робочих сценаріях ReAct, Plan-and-Execute та Agentic RAG агент стабільно обирав релевантні інструменти. Наприклад, у `react_agent.py` він коректно скомбінував ланцюжки `['run_query']`, `['run_query', 'describe_stats']` та `['run_query', 'detect_anomalies', 'linear_forecast']`, а в `agentic_rag.py`