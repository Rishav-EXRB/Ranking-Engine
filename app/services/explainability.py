from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from app.services.session_store import RankingSession


@dataclass
class ExplanationResult:
    surrogate_model: str
    surrogate_r2: float
    global_feature_importance: list[dict]
    top_entity_explanations: list[dict]


def _validate_session_for_explanations(session: RankingSession) -> None:
    if not session.criteria:
        raise ValueError("No criteria were stored for this ranking session.")

    if not session.matrix:
        raise ValueError("No ranking matrix is available for this session.")

    if len(session.matrix) != len(session.row_indices):
        raise ValueError("Stored ranking matrix and row index counts do not match.")

    if len(session.matrix) != len(session.ids):
        raise ValueError("Stored ranking matrix and entity id counts do not match.")

    if not session.scores_by_row_index:
        raise ValueError("No ranking scores were stored for this session.")

    missing_scores = [
        row_idx for row_idx in session.row_indices if row_idx not in session.scores_by_row_index
    ]
    if missing_scores:
        raise ValueError("Stored ranking scores are incomplete for this session.")


def _build_explainer(model: object, background: np.ndarray, feature_names: list[str]) -> shap.Explainer:
    if isinstance(model, RandomForestRegressor):
        return shap.TreeExplainer(model, data=background, feature_names=feature_names)
    if isinstance(model, LinearRegression):
        return shap.LinearExplainer(model, background, feature_names=feature_names)
    return shap.Explainer(model, background, feature_names=feature_names)


def _top_contributors(shap_map: dict[str, float], positive: bool) -> list[dict]:
    items = [(feature, value) for feature, value in shap_map.items()]
    if positive:
        filtered = [item for item in items if item[1] > 0]
        filtered.sort(key=lambda item: item[1], reverse=True)
    else:
        filtered = [item for item in items if item[1] < 0]
        filtered.sort(key=lambda item: item[1])

    return [
        {"feature": feature, "contribution": round(float(value), 8)}
        for feature, value in filtered[:3]
    ]


def build_shap_explanations(
    session: RankingSession,
    *,
    top_n: int = 5,
    sample_size: int = 500,
) -> ExplanationResult:
    _validate_session_for_explanations(session)

    x_matrix = np.array(session.matrix, dtype=float)

    y_scores = np.array(
        [session.scores_by_row_index[row_idx] for row_idx in session.row_indices],
        dtype=float,
    )

    if session.method == "wsm":
        model = LinearRegression()
        surrogate_name = "linear_regression"
    else:
        model = RandomForestRegressor(
            n_estimators=250,
            max_depth=8,
            random_state=42,
            n_jobs=-1,
        )
        surrogate_name = "random_forest_regressor"

    model.fit(x_matrix, y_scores)
    surrogate_r2 = float(model.score(x_matrix, y_scores))

    rng = np.random.default_rng(42)
    sampled_size = min(sample_size, len(x_matrix))
    sample_idx = rng.choice(len(x_matrix), size=sampled_size, replace=False)

    background = x_matrix[sample_idx]
    try:
        explainer = _build_explainer(model, background, session.criteria)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Unable to initialize SHAP explainer: {exc}") from exc

    try:
        global_values = explainer(x_matrix[sample_idx]).values
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Unable to compute global SHAP values: {exc}") from exc
    mean_abs = np.mean(np.abs(global_values), axis=0)

    global_importance = [
        {
            "feature": session.criteria[idx],
            "mean_abs_shap": round(float(mean_abs[idx]), 8),
        }
        for idx in range(len(session.criteria))
    ]
    global_importance.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    row_position_by_index = {
        row_idx: pos for pos, row_idx in enumerate(session.row_indices)
    }

    top_ranked = session.results[: min(top_n, len(session.results))]
    top_positions = [row_position_by_index[int(item["row_index"])] for item in top_ranked]
    try:
        top_values = explainer(x_matrix[top_positions])
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Unable to compute entity-level SHAP values: {exc}") from exc

    top_entity_explanations: list[dict] = []
    for local_idx, ranked_row in enumerate(top_ranked):
        shap_vector = top_values.values[local_idx]
        shap_map = {
            session.criteria[feature_idx]: round(float(shap_vector[feature_idx]), 8)
            for feature_idx in range(len(session.criteria))
        }

        base_value = top_values.base_values[local_idx]
        if isinstance(base_value, np.ndarray):
            base_value = float(base_value.ravel()[0])

        top_entity_explanations.append(
            {
                "entity_id": ranked_row["entity_id"],
                "rank": int(ranked_row["rank"]),
                "score": float(ranked_row["score"]),
                "base_value": round(float(base_value), 8),
                "shap_values": shap_map,
                "top_positive_contributors": _top_contributors(shap_map, positive=True),
                "top_negative_contributors": _top_contributors(shap_map, positive=False),
            }
        )

    return ExplanationResult(
        surrogate_model=surrogate_name,
        surrogate_r2=round(surrogate_r2, 6),
        global_feature_importance=global_importance,
        top_entity_explanations=top_entity_explanations,
    )
