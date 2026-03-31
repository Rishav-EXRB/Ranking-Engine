from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.models.schemas import RankRequest
from app.services.csv_inference import COST_KEYWORDS, suggest_id_column, to_float


class RankingValidationError(Exception):
    def __init__(self, errors: list[dict[str, Any]]):
        super().__init__("Ranking request validation failed")
        self.errors = errors


@dataclass
class PreparedRankingData:
    criteria: list[str]
    matrix: list[list[float]]
    ids: list[str]
    row_indices: list[int]
    criterion_values: list[dict[str, float]]
    source_rows: list[dict[str, str]]
    weights: dict[str, float]
    directions: dict[str, str]
    included_numeric_criteria: list[str]
    included_categorical_criteria: list[str]
    excluded_categorical_columns: list[str]
    dropped_columns: list[str]
    id_column_used: str
    inferred_numeric_columns: list[str]
    inferred_categorical_columns: list[str]
    row_count_input: int


def _dedupe_keep_order(values: list[str]) -> list[str]:
    seen = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _infer_direction(column_name: str) -> str:
    lowered = column_name.lower()
    if any(keyword in lowered for keyword in COST_KEYWORDS):
        return "cost"
    return "benefit"


def _normalize_weights(raw_weights: dict[str, float]) -> dict[str, float]:
    total = sum(raw_weights.values())
    if total <= 0:
        raise RankingValidationError(
            [
                {
                    "code": "invalid_weight_sum",
                    "message": "The sum of all selected criterion weights must be greater than 0.",
                }
            ]
        )
    return {column: weight / total for column, weight in raw_weights.items()}


def validate_and_prepare_data(
    request: RankRequest,
    rows: list[dict[str, str]],
    columns: list[str],
    inference: dict[str, list[str]],
) -> PreparedRankingData:
    errors: list[dict[str, Any]] = []

    if not rows:
        errors.append(
            {
                "code": "empty_csv",
                "message": "The CSV has no data rows to rank.",
            }
        )
        raise RankingValidationError(errors)

    numeric_criteria = _dedupe_keep_order(request.criteria.numeric)
    categorical_criteria = _dedupe_keep_order(request.criteria.categorical)
    dropped_columns = _dedupe_keep_order(request.dropped_columns)

    if not numeric_criteria:
        errors.append(
            {
                "code": "missing_numeric_criteria",
                "message": "At least one numeric criterion is required for ranking.",
            }
        )

    for criterion in numeric_criteria:
        if criterion not in columns:
            errors.append(
                {
                    "code": "unknown_column",
                    "column": criterion,
                    "message": f"Numeric criterion '{criterion}' was not found in CSV columns.",
                }
            )

    inferred_numeric = inference.get("numeric_columns", [])
    inferred_categorical = inference.get("categorical_columns", [])

    for criterion in numeric_criteria:
        if criterion in columns and criterion not in inferred_numeric:
            errors.append(
                {
                    "code": "not_inferred_numeric",
                    "column": criterion,
                    "message": f"Column '{criterion}' was selected as numeric but was not inferred as numeric.",
                }
            )

    included_categorical_criteria: list[str] = []
    if request.categorical_mode == "mapped":
        included_categorical_criteria = categorical_criteria
        for criterion in included_categorical_criteria:
            if criterion not in columns:
                errors.append(
                    {
                        "code": "unknown_column",
                        "column": criterion,
                        "message": f"Categorical criterion '{criterion}' was not found in CSV columns.",
                    }
                )
            elif criterion not in inferred_categorical:
                errors.append(
                    {
                        "code": "not_inferred_categorical",
                        "column": criterion,
                        "message": f"Column '{criterion}' was selected as categorical but was not inferred as categorical.",
                    }
                )

    selected_criteria = numeric_criteria + included_categorical_criteria
    if not selected_criteria:
        errors.append(
            {
                "code": "missing_criteria",
                "message": "No ranking criteria were selected.",
            }
        )

    for column in dropped_columns:
        if column not in columns:
            errors.append(
                {
                    "code": "unknown_column",
                    "column": column,
                    "message": f"Dropped column '{column}' was not found in CSV columns.",
                }
            )
        if column in selected_criteria:
            errors.append(
                {
                    "code": "dropped_column_selected",
                    "column": column,
                    "message": f"Column '{column}' cannot be both dropped and selected as a criterion.",
                }
            )

    for criterion in numeric_criteria:
        if criterion not in request.weights.numeric:
            errors.append(
                {
                    "code": "missing_weight",
                    "column": criterion,
                    "message": f"Missing numeric weight for criterion '{criterion}'.",
                }
            )

    for column, weight in request.weights.numeric.items():
        if column not in numeric_criteria:
            errors.append(
                {
                    "code": "unexpected_weight",
                    "column": column,
                    "message": f"Numeric weight for '{column}' was provided but the criterion is not selected.",
                }
            )
        elif weight <= 0:
            errors.append(
                {
                    "code": "non_positive_weight",
                    "column": column,
                    "message": f"Numeric weight for '{column}' must be greater than 0.",
                }
            )

    if request.categorical_mode == "mapped":
        for criterion in included_categorical_criteria:
            if criterion not in request.weights.categorical:
                errors.append(
                    {
                        "code": "missing_weight",
                        "column": criterion,
                        "message": f"Missing categorical weight for criterion '{criterion}'.",
                    }
                )
            if criterion not in request.categorical_mappings:
                errors.append(
                    {
                        "code": "missing_mapping",
                        "column": criterion,
                        "message": f"Missing categorical mapping for criterion '{criterion}'.",
                    }
                )

        for column, weight in request.weights.categorical.items():
            if column not in included_categorical_criteria:
                errors.append(
                    {
                        "code": "unexpected_weight",
                        "column": column,
                        "message": f"Categorical weight for '{column}' was provided but the criterion is not selected.",
                    }
                )
            elif weight <= 0:
                errors.append(
                    {
                        "code": "non_positive_weight",
                        "column": column,
                        "message": f"Categorical weight for '{column}' must be greater than 0.",
                    }
                )

        for column, mapping in request.categorical_mappings.items():
            if column not in included_categorical_criteria:
                errors.append(
                    {
                        "code": "unexpected_mapping",
                        "column": column,
                        "message": f"Mapping for '{column}' was provided but the criterion is not selected.",
                    }
                )
                continue

            for category_value, mapped_score in mapping.items():
                try:
                    float(mapped_score)
                except (TypeError, ValueError):
                    errors.append(
                        {
                            "code": "non_numeric_mapping_score",
                            "column": column,
                            "category": category_value,
                            "message": (
                                f"Mapped score for value '{category_value}' in '{column}' must be numeric."
                            ),
                        }
                    )

    resolved_directions: dict[str, str] = {}
    for criterion in selected_criteria:
        explicit_direction = request.directions.get(criterion)
        if explicit_direction is None:
            resolved_directions[criterion] = _infer_direction(criterion)
        elif explicit_direction in {"benefit", "cost"}:
            resolved_directions[criterion] = explicit_direction
        else:
            errors.append(
                {
                    "code": "invalid_direction",
                    "column": criterion,
                    "message": f"Direction for '{criterion}' must be either 'benefit' or 'cost'.",
                }
            )

    if request.id_column is not None and request.id_column not in columns:
        errors.append(
            {
                "code": "unknown_id_column",
                "column": request.id_column,
                "message": f"Configured id_column '{request.id_column}' was not found in CSV columns.",
            }
        )

    if errors:
        raise RankingValidationError(errors)

    id_column = request.id_column or suggest_id_column(rows, columns, inferred_numeric)
    id_column_used = id_column if id_column else "row_index"

    raw_weights: dict[str, float] = {}
    for criterion in numeric_criteria:
        raw_weights[criterion] = float(request.weights.numeric[criterion])
    for criterion in included_categorical_criteria:
        raw_weights[criterion] = float(request.weights.categorical[criterion])

    normalized_weights = _normalize_weights(raw_weights)

    matrix: list[list[float]] = []
    ids: list[str] = []
    row_indices: list[int] = []
    criterion_values: list[dict[str, float]] = []
    source_rows: list[dict[str, str]] = []

    mapping_errors: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        row_number = idx + 1
        current_values: dict[str, float] = {}

        for criterion in numeric_criteria:
            raw_value = row.get(criterion, "")
            parsed_value = to_float(raw_value)
            if parsed_value is None:
                mapping_errors.append(
                    {
                        "code": "missing_or_non_numeric_value",
                        "column": criterion,
                        "row": row_number,
                        "message": (
                            f"Row {row_number} has missing/non-numeric value for numeric criterion '{criterion}'."
                        ),
                    }
                )
                continue
            current_values[criterion] = parsed_value

        if request.categorical_mode == "mapped":
            for criterion in included_categorical_criteria:
                raw_value = row.get(criterion, "")
                if raw_value == "":
                    mapping_errors.append(
                        {
                            "code": "missing_value",
                            "column": criterion,
                            "row": row_number,
                            "message": f"Row {row_number} has missing value for categorical criterion '{criterion}'.",
                        }
                    )
                    continue

                mapping = request.categorical_mappings.get(criterion, {})
                if raw_value not in mapping:
                    mapping_errors.append(
                        {
                            "code": "unmapped_category_value",
                            "column": criterion,
                            "row": row_number,
                            "category": raw_value,
                            "message": (
                                f"Row {row_number} has value '{raw_value}' in '{criterion}' with no mapping score."
                            ),
                        }
                    )
                    continue

                mapped_score = to_float(mapping.get(raw_value))
                if mapped_score is None:
                    mapping_errors.append(
                        {
                            "code": "non_numeric_mapping_score",
                            "column": criterion,
                            "row": row_number,
                            "category": raw_value,
                            "message": (
                                f"Mapped score for '{raw_value}' in '{criterion}' is not numeric."
                            ),
                        }
                    )
                    continue

                current_values[criterion] = mapped_score

        if len(current_values) != len(selected_criteria):
            continue

        row_id = row.get(id_column, "") if id_column else ""
        if not row_id:
            row_id = f"row_{row_number}"

        matrix.append([current_values[criterion] for criterion in selected_criteria])
        criterion_values.append(current_values)
        source_rows.append(row)
        ids.append(row_id)
        row_indices.append(row_number)

    if mapping_errors:
        raise RankingValidationError(mapping_errors)

    excluded_categorical_columns = [
        column for column in inferred_categorical if column not in included_categorical_criteria
    ]

    return PreparedRankingData(
        criteria=selected_criteria,
        matrix=matrix,
        ids=ids,
        row_indices=row_indices,
        criterion_values=criterion_values,
        source_rows=source_rows,
        weights=normalized_weights,
        directions=resolved_directions,
        included_numeric_criteria=numeric_criteria,
        included_categorical_criteria=included_categorical_criteria,
        excluded_categorical_columns=excluded_categorical_columns,
        dropped_columns=dropped_columns,
        id_column_used=id_column_used,
        inferred_numeric_columns=inferred_numeric,
        inferred_categorical_columns=inferred_categorical,
        row_count_input=len(rows),
    )
