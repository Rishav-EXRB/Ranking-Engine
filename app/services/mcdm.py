from __future__ import annotations

import math

from app.services.validation import PreparedRankingData


def vector_normalize(matrix: list[list[float]]) -> list[list[float]]:
    if not matrix:
        return []

    row_count = len(matrix)
    col_count = len(matrix[0])

    denominators: list[float] = []
    for col_idx in range(col_count):
        denom = math.sqrt(sum(matrix[row_idx][col_idx] ** 2 for row_idx in range(row_count)))
        denominators.append(denom)

    normalized: list[list[float]] = []
    for row_idx in range(row_count):
        row_values: list[float] = []
        for col_idx in range(col_count):
            denom = denominators[col_idx]
            value = matrix[row_idx][col_idx] / denom if denom > 0 else 0.0
            row_values.append(value)
        normalized.append(row_values)

    return normalized


def rank_topsis(data: PreparedRankingData) -> list[dict]:
    normalized = vector_normalize(data.matrix)
    criteria = data.criteria

    weighted: list[list[float]] = []
    for row in normalized:
        weighted.append([row[idx] * data.weights[criteria[idx]] for idx in range(len(criteria))])

    ideal_best: list[float] = []
    ideal_worst: list[float] = []

    for col_idx, criterion in enumerate(criteria):
        column_values = [row[col_idx] for row in weighted]
        if data.directions[criterion] == "benefit":
            ideal_best.append(max(column_values))
            ideal_worst.append(min(column_values))
        else:
            ideal_best.append(min(column_values))
            ideal_worst.append(max(column_values))

    scores: list[float] = []
    for row in weighted:
        distance_best = math.sqrt(
            sum((row[col_idx] - ideal_best[col_idx]) ** 2 for col_idx in range(len(criteria)))
        )
        distance_worst = math.sqrt(
            sum((row[col_idx] - ideal_worst[col_idx]) ** 2 for col_idx in range(len(criteria)))
        )

        denominator = distance_best + distance_worst
        score = distance_worst / denominator if denominator > 0 else 0.0
        scores.append(score)

    return _build_ranked_rows(data, scores)


def rank_wsm(data: PreparedRankingData) -> list[dict]:
    normalized = vector_normalize(data.matrix)
    criteria = data.criteria

    scores: list[float] = []
    for row in normalized:
        score = 0.0
        for col_idx, criterion in enumerate(criteria):
            value = row[col_idx]
            if data.directions[criterion] == "cost":
                value = 1.0 - value
            score += data.weights[criterion] * value
        scores.append(score)

    return _build_ranked_rows(data, scores)


def _build_ranked_rows(data: PreparedRankingData, scores: list[float]) -> list[dict]:
    order = sorted(
        range(len(scores)),
        key=lambda idx: (-scores[idx], data.ids[idx], data.row_indices[idx]),
    )

    ranked_rows: list[dict] = []
    for rank_position, idx in enumerate(order, start=1):
        ranked_rows.append(
            {
                "rank": rank_position,
                "entity_id": data.ids[idx],
                "row_index": data.row_indices[idx],
                "score": round(scores[idx], 10),
                "criteria_values": data.criterion_values[idx],
                "row": data.source_rows[idx],
            }
        )

    return ranked_rows
