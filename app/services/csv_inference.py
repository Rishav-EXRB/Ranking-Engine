from __future__ import annotations

import csv
import io
from typing import Any


COST_KEYWORDS = (
    "cost",
    "time",
    "churn",
    "latency",
    "delay",
    "risk",
    "defect",
    "error",
    "loss",
    "between",
)


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


async def read_csv_upload(upload_file: Any) -> tuple[list[str], list[dict[str, str]]]:
    content = await upload_file.read()
    if not content:
        raise ValueError("Uploaded CSV file is empty")

    decoded = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            decoded = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise ValueError("Unable to decode uploaded CSV file")

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise ValueError("CSV header row is missing")

    columns = [str(col).strip() for col in reader.fieldnames]
    rows: list[dict[str, str]] = []

    for row in reader:
        normalized = {}
        for col in columns:
            value = row.get(col, "") if row else ""
            normalized[col] = "" if value is None else str(value).strip()
        rows.append(normalized)

    return columns, rows


def infer_column_types(
    rows: list[dict[str, str]],
    columns: list[str],
    numeric_threshold: float = 0.9,
) -> dict[str, list[str]]:
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []

    for column in columns:
        values = [row.get(column, "").strip() for row in rows]
        non_empty = [value for value in values if value != ""]

        if not non_empty:
            categorical_columns.append(column)
            continue

        numeric_count = sum(1 for value in non_empty if to_float(value) is not None)
        ratio = numeric_count / len(non_empty)

        if ratio >= numeric_threshold:
            numeric_columns.append(column)
        else:
            categorical_columns.append(column)

    return {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
    }


def unique_counts(rows: list[dict[str, str]], columns: list[str]) -> dict[str, int]:
    return {
        column: len({row.get(column, "") for row in rows if row.get(column, "") != ""})
        for column in columns
    }


def suggest_id_column(
    rows: list[dict[str, str]],
    columns: list[str],
    numeric_columns: list[str],
) -> str | None:
    if not rows:
        return None

    row_count = len(rows)
    for column in columns:
        if column in numeric_columns:
            continue

        values = [row.get(column, "") for row in rows]
        if any(value == "" for value in values):
            continue

        if len(set(values)) == row_count:
            return column

    return None


def build_validation_hints(
    rows: list[dict[str, str]],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, Any]:
    row_count = len(rows)

    high_cardinality_categoricals: list[str] = []
    for column in categorical_columns:
        values = [row.get(column, "") for row in rows if row.get(column, "") != ""]
        if not values:
            continue
        unique_ratio = len(set(values)) / max(len(values), 1)
        if unique_ratio >= 0.9:
            high_cardinality_categoricals.append(column)

    constant_numeric_columns: list[str] = []
    for column in numeric_columns:
        parsed_values = [to_float(row.get(column, "")) for row in rows]
        present_values = [value for value in parsed_values if value is not None]
        if present_values and len(set(present_values)) == 1:
            constant_numeric_columns.append(column)

    suggested_cost_columns = [
        column
        for column in numeric_columns
        if any(keyword in column.lower() for keyword in COST_KEYWORDS)
    ]

    return {
        "row_count": row_count,
        "high_cardinality_categoricals": high_cardinality_categoricals,
        "constant_numeric_columns": constant_numeric_columns,
        "suggested_cost_columns": suggested_cost_columns,
    }
