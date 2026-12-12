"""
Крок 10. Інтеграційні та юніт-тести (pytest) для всіх компонентів Data Analyst (Варіант 5).
Працюють без викликів зовнішнього LLM API.
"""

import json
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import ValidationError

from agentic_rag import knowledge_search
from guarded_react import MAX_STEPS, TIMEOUT_SEC, guarded_agent
from hitl_demo import is_risky_tool
from plan_execute import ReplanDecision, should_continue
from react_agent import react_graph
from structured_logging import Plan, PlanStep, TrajectoryLogger
from tools import (
    MOCK_DB,
    DeleteRecordsInput,
    DescribeStatsInput,
    DetectAnomaliesInput,
    LinearForecastInput,
    RunQueryInput,
    delete_records,
    describe_stats,
    detect_anomalies,
    linear_forecast,
    reset_mock_db,
    run_query,
)


@pytest.fixture(autouse=True)
def _clean_mock_db():
    """Скидає mock-БД перед кожним тестом."""
    reset_mock_db()
    yield
    reset_mock_db()


# ══════════════════════════════════════════════════════════════════
# 1. Тести валідації Pydantic-схем
# ══════════════════════════════════════════════════════════════════
class TestPydanticSchemas:
    def test_run_query_valid(self):
        inp = RunQueryInput(table="sales_2026", where_clause="quarter = 'Q4'", aggregation="sum")
        assert inp.table == "sales_2026"
        assert inp.aggregation == "sum"

    def test_run_query_invalid_table(self):
        with pytest.raises(ValidationError):
            RunQueryInput(table="unknown_table")

    def test_run_query_sql_injection_blocked(self):
        with pytest.raises(ValidationError):
            RunQueryInput(table="sales_2026", where_clause="1=1; DROP TABLE sales_2026")

    def test_describe_stats_valid(self):
        inp = DescribeStatsInput(data_json="[100, 200, 300]")
        assert inp.data_json == "[100, 200, 300]"

    def test_describe_stats_too_few_items(self):
        with pytest.raises(ValidationError):
            DescribeStatsInput(data_json="[100]")

    def test_detect_anomalies_valid(self):
        inp = DetectAnomaliesInput(values=[10, 12, 11, 50], method="iqr")
        assert inp.method == "iqr"

    def test_detect_anomalies_nan_blocked(self):
        with pytest.raises(ValidationError):
            DetectAnomaliesInput(values=[10.0, float("nan"), 12.0, 13.0])

    def test_linear_forecast_periods_bounds(self):
        with pytest.raises(ValidationError):
            LinearForecastInput(values=[100, 120, 140], periods_ahead=0)
        with pytest.raises(ValidationError):
            LinearForecastInput(values=[100, 120, 140], periods_ahead=25)

    def test_delete_records_empty_where_blocked(self):
        with pytest.raises(ValidationError):
            DeleteRecordsInput(table="sales_2026", where_clause="  ")

    def test_delete_records_valid(self):
        inp = DeleteRecordsInput(table="sales_2026", where_clause="month = '2026-11'")
        assert inp.table == "sales_2026"


# ══════════════════════════════════════════════════════════════════
# 2. Тести виконання інструментів та JSON-контракту
# ══════════════════════════════════════════════════════════════════
class TestToolsExecution:
    def test_run_query_mykolaiv_sum(self):
        res = json.loads(
            run_query.invoke(
                {"table": "sales_2026", "where_clause": "region = 'Миколаїв'", "aggregation": "sum"}
            )
        )
        assert res["status"] == "ok"
        assert res["data"]["values"]["revenue"] == 1110000.0

    def test_describe_stats_2026(self):
        revs = [r["revenue"] for r in MOCK_DB["sales_2026"]]
        res = json.loads(describe_stats.invoke({"data_json": json.dumps(revs)}))
        assert res["status"] == "ok"
        assert res["data"]["count"] == 12
        assert res["data"]["sum"] == 1796000.0
        assert res["data"]["median"] == 136000.0

    def test_detect_anomalies_finds_november_iqr(self):
        revs = [r["revenue"] for r in MOCK_DB["sales_2026"]]
        res = json.loads(detect_anomalies.invoke({"values": revs, "method": "iqr"}))
        assert res["status"] == "ok"
        anomalies = res["data"]["anomalies"]
        assert len(anomalies) == 1
        assert anomalies[0]["index"] == 10
        assert anomalies[0]["value"] == 315000.0

    def test_linear_forecast_q1_2027(self):
        revs = [r["revenue"] for r in MOCK_DB["sales_2026"]]
        res = json.loads(linear_forecast.invoke({"values": revs, "periods_ahead": 3}))
        assert res["status"] == "ok"
        assert len(res["data"]["forecast"]) == 3
        assert res["data"]["forecast"][0]["period"] == 13

    def test_delete_records_removes_single_row(self):
        res = json.loads(
            delete_records.invoke({"table": "sales_2026", "where_clause": "month = '2026-11'"})
        )
        assert res["status"] == "ok"
        assert res["data"]["deleted_count"] == 1
        assert res["data"]["remaining_count"] == 11
        assert len(MOCK_DB["sales_2026"]) == 11


# ══════════════════════════════════════════════════════════════════
# 3. Тести Structured Outputs, TrajectoryLogger та Guards
# ══════════════════════════════════════════════════════════════════
class TestStructuredAndGuards:
    def test_plan_and_replan_models(self):
        plan = Plan(
            goal="Аналіз 2026",
            steps=[PlanStep(step_id=1, description="Витягти sales_2026", tool_name="run_query")],
            reasoning="Послідовний аналіз",
        )
        assert len(plan.steps) == 1
        decision = ReplanDecision(action="finish", final_answer="Готово")
        assert decision.action == "finish"
        assert decision.reasoning  # значення за замовчуванням

    def test_should_continue_stops_on_replan_limit(self):
        state = {
            "messages": [],
            "task": "t",
            "plan": ["step1"],
            "completed_steps": [],
            "current_step_idx": 0,
            "response": "",
            "replan_count": 4,
        }
        assert should_continue(state) == "finish"

    def test_trajectory_logger_save(self, tmp_path):
        log_file = tmp_path / "traj.json"
        tl = TrajectoryLogger(str(log_file))
        tl.log_step(1, "planner", "in", "out", 0.42, tool_name="run_query")
        tl.save()
        assert log_file.exists()
        assert tl.summary()["total_steps"] == 1
        assert tl.summary()["unique_tools"] == ["run_query"]

    def test_guarded_agent_max_steps_and_timeout(self):
        res_steps = guarded_agent.invoke(
            {
                "messages": [HumanMessage(content="test")],
                "step_count": MAX_STEPS,
                "start_time": time.time(),
                "trajectory": [],
                "last_tool_calls": [],
            }
        )
        assert "ліміт" in res_steps["messages"][-1].content.lower()

        res_timeout = guarded_agent.invoke(
            {
                "messages": [HumanMessage(content="test")],
                "step_count": 0,
                "start_time": time.time() - (TIMEOUT_SEC + 5),
                "trajectory": [],
                "last_tool_calls": [],
            }
        )
        assert "таймаут" in res_timeout["messages"][-1].content.lower()


# ══════════════════════════════════════════════════════════════════
# 4. Тести Agentic RAG (ChromaDB), SqliteSaver та HITL-маршрутизації
# ══════════════════════════════════════════════════════════════════
class TestRAGCheckpointerHITL:
    def test_knowledge_search_returns_docs(self):
        res = json.loads(knowledge_search.invoke({"query": "KPI Q1 2027 delete_records"}))
        assert res["status"] == "ok"
        assert len(res["results"]) >= 1

    def test_sqlite_checkpointer_state_roundtrip(self, tmp_path):
        db_path = str(tmp_path / "test_state.db")
        with SqliteSaver.from_conn_string(db_path) as cp:
            graph = react_graph.compile(checkpointer=cp)
            cfg = {"configurable": {"thread_id": "pytest-thread"}}
            graph.update_state(cfg, {"messages": [HumanMessage(content="Привіт")]})
            snap = graph.get_state(cfg)
            assert len(snap.values["messages"]) == 1

    def test_hitl_router_distinguishes_risky_and_safe(self):
        risky_msg = AIMessage(
            content="",
            tool_calls=[{"name": "delete_records", "args": {"table": "sales_2026", "where_clause": "id = 1"}, "id": "1"}],
        )
        safe_msg = AIMessage(
            content="",
            tool_calls=[{"name": "run_query", "args": {"table": "sales_2026"}, "id": "2"}],
        )
        assert is_risky_tool({"messages": [risky_msg]}) == "risky"
        assert is_risky_tool({"messages": [safe_msg]}) == "safe_tools"