from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


Direction = Literal["benefit", "cost"]
Method = Literal["topsis", "wsm"]
CategoricalMode = Literal["drop", "mapped"]


class CriteriaSelection(BaseModel):
    numeric: list[str] = Field(default_factory=list)
    categorical: list[str] = Field(default_factory=list)


class WeightsSelection(BaseModel):
    numeric: dict[str, float] = Field(default_factory=dict)
    categorical: dict[str, float] = Field(default_factory=dict)


class RankRequest(BaseModel):
    method: Method
    criteria: CriteriaSelection
    weights: WeightsSelection
    directions: dict[str, Direction] = Field(default_factory=dict)
    categorical_mode: CategoricalMode = "drop"
    categorical_mappings: dict[str, dict[str, float]] = Field(default_factory=dict)
    dropped_columns: list[str] = Field(default_factory=list)
    dedupe_by_entity_id: bool = True
    id_column: str | None = None
    top_k: int | None = Field(default=None, ge=1)


class AnalyzeResponse(BaseModel):
    row_count: int
    column_count: int
    columns: list[str]
    inferred_numeric_columns: list[str]
    inferred_categorical_columns: list[str]
    unique_counts: dict[str, int]
    suggested_id_column: str | None
    validation_hints: dict[str, Any]


class RankingRow(BaseModel):
    rank: int
    entity_id: str
    row_index: int
    score: float
    criteria_values: dict[str, float]
    row: dict[str, str]


class RankingDiagnostics(BaseModel):
    row_count_input: int
    row_count_ranked: int
    inferred_numeric_columns: list[str]
    inferred_categorical_columns: list[str]
    included_numeric_criteria: list[str]
    included_categorical_criteria: list[str]
    excluded_categorical_columns: list[str]
    dropped_columns: list[str] = Field(default_factory=list)
    dedupe_by_entity_id: bool = False
    rows_removed_by_dedup: int = 0
    normalized_weights: dict[str, float]
    resolved_directions: dict[str, Direction]
    id_column_used: str
    categorical_mode: CategoricalMode
    method: Method


class RankingResponse(BaseModel):
    session_id: str
    method: Method
    results: list[RankingRow]
    diagnostics: RankingDiagnostics


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class GlobalFeatureImportance(BaseModel):
    feature: str
    mean_abs_shap: float


class EntityExplanation(BaseModel):
    entity_id: str
    rank: int
    score: float
    base_value: float
    shap_values: dict[str, float]
    top_positive_contributors: list[FeatureContribution]
    top_negative_contributors: list[FeatureContribution]


class ExplainRequest(BaseModel):
    session_id: str
    top_n: int = Field(default=5, ge=1, le=25)
    sample_size: int = Field(default=500, ge=50, le=5000)


class ExplainResponse(BaseModel):
    session_id: str
    method: Method
    surrogate_model: str
    surrogate_r2: float
    global_feature_importance: list[GlobalFeatureImportance]
    top_entity_explanations: list[EntityExplanation]


class ChatRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1)
    max_rows_context: int = Field(default=15, ge=3, le=50)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    source_mode: str


class SessionSummary(BaseModel):
    session_id: str
    created_at: float
    method: Method
    criteria: list[str]
    row_count: int
    top_entity_id: str | None
    top_score: float | None


class SessionDetailResponse(BaseModel):
    session_id: str
    created_at: float
    method: Method
    criteria: list[str]
    diagnostics: RankingDiagnostics
    results: list[RankingRow]
    has_explanation_cache: bool
    chat_history: list[dict[str, str]]
