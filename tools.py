"""
Крок 2. Реалізація 5 інструментів Data Analyst (Варіант 5) із Pydantic v2 схемами та валідацією.
Кожен інструмент повертає JSON-рядок: {"status": "ok", "data": ...} або {"status": "error", "error": ...}.
"""

import copy
import json
import math
import re
import statistics
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

# ── Mock-база даних для Data Analyst ─────────────────────────────
INITIAL_TABLES: dict[str, list[dict[str, Any]]] = {
    "sales_2026": [
        {"id": 1, "month": "2026-01", "quarter": "Q1", "revenue": 102000.0, "orders": 410, "region": "Миколаїв"},
        {"id": 2, "month": "2026-02", "quarter": "Q1", "revenue": 108000.0, "orders": 430, "region": "Миколаїв"},
        {"id": 3, "month": "2026-03", "quarter": "Q1", "revenue": 115000.0, "orders": 460, "region": "Львів"},
        {"id": 4, "month": "2026-04", "quarter": "Q2", "revenue": 121000.0, "orders": 485, "region": "Миколаїв"},
        {"id": 5, "month": "2026-05", "quarter": "Q2", "revenue": 129000.0, "orders": 510, "region": "Одеса"},
        {"id": 6, "month": "2026-06", "quarter": "Q2", "revenue": 134000.0, "orders": 530, "region": "Миколаїв"},
        {"id": 7, "month": "2026-07", "quarter": "Q3", "revenue": 138000.0, "orders": 545, "region": "Дніпро"},
        {"id": 8, "month": "2026-08", "quarter": "Q3", "revenue": 144000.0, "orders": 560, "region": "Львів"},
        {"id": 9, "month": "2026-09", "quarter": "Q3", "revenue": 152000.0, "orders": 590, "region": "Миколаїв"},
        {"id": 10, "month": "2026-10", "quarter": "Q4", "revenue": 160000.0, "orders": 615, "region": "Одеса"},
        {"id": 11, "month": "2026-11", "quarter": "Q4", "revenue": 315000.0, "orders": 1180, "region": "Миколаїв"},
        {"id": 12, "month": "2026-12", "quarter": "Q4", "revenue": 178000.0, "orders": 670, "region": "Миколаїв"},
    ],
    "products": [
        {"id": 1, "name": "Ноутбук Pro 15", "category": "Електроніка", "price": 42000.0, "stock": 18},
        {"id": 2, "name": "Монітор 27 4K", "category": "Електроніка", "price": 16500.0, "stock": 34},
        {"id": 3, "name": "Крісло Ergo", "category": "Меблі", "price": 11200.0, "stock": 12},
        {"id": 4, "name": "Стіл Standing", "category": "Меблі", "price": 18900.0, "stock": 7},
    ],
}

MOCK_DB: dict[str, list[dict[str, Any]]] = copy.deepcopy(INITIAL_TABLES)
ALLOWED_TABLES = set(INITIAL_TABLES.keys())


def reset_mock_db() -> None:
    """Скидає mock-базу до початкового стану (для тестів та HITL-демо)."""
    MOCK_DB.clear()
    MOCK_DB.update(copy.deepcopy(INITIAL_TABLES))


def _ok(data: Any) -> str:
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _err(message: str) -> str:
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


def _matches_where(row: dict[str, Any], where_clause: str) -> bool:
    """Безпечний парсер простих умов WHERE (підтримує =, !=, >, <, >=, <= та AND)."""
    clause = where_clause.strip()
    if not clause:
        return True

    for part in re.split(r"\s+AND\s+", clause, flags=re.IGNORECASE):
        match = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*(=|!=|>=|<=|>|<)\s*(.+)$", part.strip())
        if not match:
            raise ValueError(f"Некоректний синтаксис where_clause: '{part}'. Очікується 'column op value'.")

        col, op, raw_val = match.groups()
        if col not in row:
            raise ValueError(f"Колонку '{col}' не знайдено. Доступні: {list(row.keys())}.")

        raw_val = raw_val.strip().strip("'\"")
        row_val = row[col]
        lhs: Any = float(row_val) if isinstance(row_val, (int, float)) else str(row_val)
        rhs: Any = float(raw_val) if isinstance(row_val, (int, float)) else str(raw_val)

        if op == "=" and not (lhs == rhs):
            return False
        if op == "!=" and not (lhs != rhs):
            return False
        if op == ">" and not (lhs > rhs):
            return False
        if op == "<" and not (lhs < rhs):
            return False
        if op == ">=" and not (lhs >= rhs):
            return False
        if op == "<=" and not (lhs <= rhs):
            return False
    return True


# ══════════════════════════════════════════════════════════════════
# Pydantic-схеми для інструментів
# ══════════════════════════════════════════════════════════════════

class RunQueryInput(BaseModel):
    """Вхідні дані для SQL-подібного SELECT-запиту."""

    table: str = Field(
        ...,
        description="Назва таблиці: 'sales_2026' (щомісячні продажі 2026) або 'products'.",
    )
    columns: list[str] | None = Field(
        default=None,
        description="Колонки вибірки (напр. ['month', 'revenue']). Якщо None — усі колонки.",
    )
    where_clause: str | None = Field(
        default=None,
        description="Умова фільтрації (напр. \"quarter = 'Q4'\" або \"revenue > 150000\").",
    )
    aggregation: Literal["none", "sum", "avg", "min", "max", "count"] = Field(
        default="none",
        description="Агрегація числових колонок: none, sum, avg, min, max, count.",
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, v: str) -> str:
        name = v.strip().lower()
        if name not in ALLOWED_TABLES:
            raise ValueError(f"Невідома таблиця '{v}'. Доступні: {sorted(ALLOWED_TABLES)}.")
        return name

    @field_validator("where_clause")
    @classmethod
    def validate_where_safety(cls, v: str | None) -> str | None:
        if v is None:
            return None
        forbidden = (";", "--", "drop ", "delete ", "insert ", "update ")
        if any(tok in v.lower() for tok in forbidden):
            raise ValueError("Виявлено заборонені SQL-конструкції у where_clause.")
        return v.strip()


class DescribeStatsInput(BaseModel):
    """Вхідні дані для розрахунку описової статистики."""

    data_json: str = Field(
        ...,
        description="JSON-рядок зі списком чисел (мінімум 2 значення), напр. '[102000, 108000, 115000]'.",
    )

    @field_validator("data_json")
    @classmethod
    def validate_data_json(cls, v: str) -> str:
        try:
            parsed = json.loads(v)
        except json.JSONDecodeError as exc:
            raise ValueError(f"data_json має бути валідним JSON: {exc}") from exc
        if not isinstance(parsed, list) or len(parsed) < 2:
            raise ValueError("data_json має містити список щонайменше з 2 числових значень.")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in parsed):
            raise ValueError("Усі елементи списку в data_json повинні бути числами.")
        return v


class DetectAnomaliesInput(BaseModel):
    """Вхідні дані для детекції статистичних аномалій."""

    values: list[float] = Field(
        ...,
        description="Список числових значень (мінімум 4 елементи), напр. щомісячна виручка.",
    )
    method: Literal["z-score", "iqr"] = Field(
        default="iqr",
        description="Метод виявлення аномалій: 'z-score' (|z| > 2.0) або 'iqr' (правило 1.5*IQR).",
    )

    @field_validator("values")
    @classmethod
    def validate_values(cls, v: list[float]) -> list[float]:
        if len(v) < 4:
            raise ValueError("Для детекції аномалій потрібно щонайменше 4 числових значення.")
        if any(math.isnan(x) or math.isinf(x) for x in v):
            raise ValueError("Список values не може містити NaN або Inf.")
        return v


class LinearForecastInput(BaseModel):
    """Вхідні дані для лінійного прогнозу (OLS)."""

    values: list[float] = Field(
        ...,
        description="Історичний часовий ряд чисел (мінімум 3 точки).",
    )
    periods_ahead: int = Field(
        default=3,
        ge=1,
        le=24,
        description="Кількість майбутніх періодів прогнозу (1–24, напр. 3 для кварталу).",
    )

    @field_validator("values")
    @classmethod
    def validate_values(cls, v: list[float]) -> list[float]:
        if len(v) < 3:
            raise ValueError("Для лінійного прогнозу потрібно щонайменше 3 точки.")
        return v


class DeleteRecordsInput(BaseModel):
    """Вхідні дані для видалення записів (РИЗИКОВА ОПЕРАЦІЯ — потребує HITL)."""

    table: str = Field(..., description="Назва таблиці ('sales_2026' або 'products').")
    where_clause: str = Field(
        ...,
        description="Обов'язкова умова WHERE (напр. \"month = '2026-11'\"). Порожня умова заборонена.",
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, v: str) -> str:
        name = v.strip().lower()
        if name not in ALLOWED_TABLES:
            raise ValueError(f"Невідома таблиця '{v}'. Доступні: {sorted(ALLOWED_TABLES)}.")
        return name

    @field_validator("where_clause")
    @classmethod
    def validate_non_empty_where(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned or len(cleaned) < 3:
            raise ValueError("where_clause обов'язковий: видалення всієї таблиці заборонено.")
        return cleaned


# ══════════════════════════════════════════════════════════════════
# Реалізація інструментів
# ══════════════════════════════════════════════════════════════════

@tool(args_schema=RunQueryInput)
def run_query(
    table: str,
    columns: list[str] | None = None,
    where_clause: str | None = None,
    aggregation: Literal["none", "sum", "avg", "min", "max", "count"] = "none",
) -> str:
    """Виконує SQL-подібний SELECT-запит до mock-таблиць ('sales_2026', 'products')."""
    try:
        rows = MOCK_DB[table]
        filtered = [r for r in rows if _matches_where(r, where_clause or "")]

        if columns:
            if filtered:
                missing = [c for c in columns if c not in filtered[0]]
                if missing:
                    return _err(f"Колонки {missing} відсутні у таблиці '{table}'.")
            projected = [{c: r[c] for c in columns} for r in filtered]
        else:
            projected = filtered

        if aggregation == "none":
            return _ok({"table": table, "row_count": len(projected), "rows": projected})
        if aggregation == "count":
            return _ok({"table": table, "aggregation": "count", "value": len(projected)})
        if not projected:
            return _ok({"table": table, "aggregation": aggregation, "values": {}})

        numeric_cols = [
            k for k, val in projected[0].items()
            if isinstance(val, (int, float)) and k != "id"
        ]
        if not numeric_cols:
            return _err("Немає числових колонок для виконання агрегації.")

        agg_result: dict[str, float] = {}
        for col in numeric_cols:
            vals = [float(r[col]) for r in projected]
            if aggregation == "sum":
                agg_result[col] = round(sum(vals), 2)
            elif aggregation == "avg":
                agg_result[col] = round(statistics.mean(vals), 2)
            elif aggregation == "min":
                agg_result[col] = round(min(vals), 2)
            elif aggregation == "max":
                agg_result[col] = round(max(vals), 2)

        return _ok({"table": table, "row_count": len(projected), "aggregation": aggregation, "values": agg_result})
    except Exception as exc:
        return _err(str(exc))


@tool(args_schema=DescribeStatsInput)
def describe_stats(data_json: str) -> str:
    """Обчислює описову статистику (count, sum, mean, median, std, min, max) для JSON-списку чисел."""
    try:
        values = [float(x) for x in json.loads(data_json)]
        return _ok(
            {
                "count": len(values),
                "sum": round(sum(values), 2),
                "mean": round(statistics.mean(values), 2),
                "median": round(statistics.median(values), 2),
                "std": round(statistics.stdev(values), 2),
                "min": round(min(values), 2),
                "max": round(max(values), 2),
            }
        )
    except Exception as exc:
        return _err(str(exc))


@tool(args_schema=DetectAnomaliesInput)
def detect_anomalies(values: list[float], method: Literal["z-score", "iqr"] = "iqr") -> str:
    """Виявляє статистичні аномалії у числовому ряді методом 'z-score' або 'iqr'."""
    try:
        anomalies: list[dict[str, Any]] = []

        if method == "z-score":
            mean_val = statistics.mean(values)
            std_val = statistics.stdev(values)
            if std_val == 0:
                return _ok({"method": method, "anomalies": [], "note": "Стандартне відхилення = 0."})
            for idx, val in enumerate(values):
                z = (val - mean_val) / std_val
                if abs(z) > 2.0:
                    anomalies.append({"index": idx, "value": val, "z_score": round(z, 2)})
            return _ok(
                {
                    "method": method,
                    "mean": round(mean_val, 2),
                    "std": round(std_val, 2),
                    "threshold_z": 2.0,
                    "anomalies": anomalies,
                }
            )

        sorted_vals = sorted(values)
        n = len(sorted_vals)
        q1 = statistics.median(sorted_vals[: n // 2])
        q3 = statistics.median(sorted_vals[(n + 1) // 2 :])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        for idx, val in enumerate(values):
            if val < lower or val > upper:
                anomalies.append({"index": idx, "value": val})

        return _ok(
            {
                "method": method,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "anomalies": anomalies,
            }
        )
    except Exception as exc:
        return _err(str(exc))


@tool(args_schema=LinearForecastInput)
def linear_forecast(values: list[float], periods_ahead: int = 3) -> str:
    """Будує лінійний прогноз (метод найменших квадратів) на periods_ahead періодів уперед."""
    try:
        n = len(values)
        xs = list(range(1, n + 1))
        mean_x = statistics.mean(xs)
        mean_y = statistics.mean(values)

        ss_xx = sum((x - mean_x) ** 2 for x in xs)
        ss_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, values))

        slope = ss_xy / ss_xx if ss_xx != 0 else 0.0
        intercept = mean_y - slope * mean_x

        ss_tot = sum((y - mean_y) ** 2 for y in values)
        ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, values))
        r_squared = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 1.0

        forecast = [
            {"period": n + step, "predicted_value": round(intercept + slope * (n + step), 2)}
            for step in range(1, periods_ahead + 1)
        ]
        return _ok(
            {
                "slope_per_period": round(slope, 2),
                "intercept": round(intercept, 2),
                "r_squared": round(r_squared, 4),
                "periods_ahead": periods_ahead,
                "forecast": forecast,
            }
        )
    except Exception as exc:
        return _err(str(exc))


@tool(args_schema=DeleteRecordsInput)
def delete_records(table: str, where_clause: str) -> str:
    """Видаляє записи з таблиці за умовою where_clause. РИЗИКОВА ОПЕРАЦІЯ — потребує підтвердження оператора."""
    try:
        rows = MOCK_DB[table]
        kept, deleted = [], []
        for row in rows:
            if _matches_where(row, where_clause):
                deleted.append(row)
            else:
                kept.append(row)
        MOCK_DB[table] = kept
        return _ok(
            {
                "table": table,
                "where_clause": where_clause,
                "deleted_count": len(deleted),
                "remaining_count": len(kept),
                "deleted_records": deleted,
            }
        )
    except Exception as exc:
        return _err(str(exc))


# Список усіх інструментів та безпечних інструментів (без delete_records)
all_tools = [run_query, describe_stats, detect_anomalies, linear_forecast, delete_records]
safe_tools = [run_query, describe_stats, detect_anomalies, linear_forecast]


if __name__ == "__main__":
    print("✅ Pydantic-схеми RunQueryInput, DescribeStatsInput, DetectAnomaliesInput, LinearForecastInput, DeleteRecordsInput визначено.")
    print("✅ Інструменти створено:", [t.name for t in all_tools])
    revs = [r["revenue"] for r in MOCK_DB["sales_2026"]]
    print("  run_query (Q4):", run_query.invoke({"table": "sales_2026", "where_clause": "quarter = 'Q4'"}))
    print("  describe_stats:", describe_stats.invoke({"data_json": json.dumps(revs)}))
    print("  detect_anomalies (iqr):", detect_anomalies.invoke({"values": revs, "method": "iqr"}))
    print("  linear_forecast (3 міс.):", linear_forecast.invoke({"values": revs, "periods_ahead": 3}))