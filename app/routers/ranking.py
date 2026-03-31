from __future__ import annotations

import json

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from pydantic import ValidationError

from app.models.schemas import (
    AnalyzeResponse,
    ChatRequest,
    ChatResponse,
    ExplainRequest,
    ExplainResponse,
    RankRequest,
    SessionDetailResponse,
    SessionSummary,
    RankingResponse,
)
from app.services.csv_inference import (
    build_validation_hints,
    infer_column_types,
    read_csv_upload,
    suggest_id_column,
    unique_counts,
)
from app.services.explainability import build_shap_explanations
from app.services.llm_chat import generate_chat_answer
from app.services.mcdm import rank_topsis, rank_wsm
from app.services.session_store import (
    append_chat_history,
    create_session,
    get_session,
    get_storage_mode,
    list_sessions,
    update_explanation_cache,
)
from app.services.validation import RankingValidationError, validate_and_prepare_data


router = APIRouter()


def _dedupe_ranked_rows_by_entity_id(ranked_rows: list[dict]) -> tuple[list[dict], int]:
    seen: set[str] = set()
    deduped: list[dict] = []
    removed = 0

    for row in ranked_rows:
        entity_id = str(row.get("entity_id", ""))
        if entity_id in seen:
            removed += 1
            continue
        seen.add(entity_id)
        deduped.append(row)

    for new_rank, row in enumerate(deduped, start=1):
        row["rank"] = new_rank

    return deduped, removed


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "session_storage": get_storage_mode()}


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_csv(file: UploadFile = File(...)) -> AnalyzeResponse:
    try:
        columns, rows = await read_csv_upload(file)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    inference = infer_column_types(rows, columns)
    suggested_id = suggest_id_column(rows, columns, inference["numeric_columns"])

    return AnalyzeResponse(
        row_count=len(rows),
        column_count=len(columns),
        columns=columns,
        inferred_numeric_columns=inference["numeric_columns"],
        inferred_categorical_columns=inference["categorical_columns"],
        unique_counts=unique_counts(rows, columns),
        suggested_id_column=suggested_id,
        validation_hints=build_validation_hints(
            rows,
            inference["numeric_columns"],
            inference["categorical_columns"],
        ),
    )


@router.post("/rank", response_model=RankingResponse)
async def rank_csv(
    file: UploadFile = File(...),
    config: str = Form(...),
) -> RankingResponse:
    try:
        rank_config = RankRequest.model_validate(json.loads(config))
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"errors": [{"code": "invalid_json", "message": str(exc)}]},
        ) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"errors": exc.errors()},
        ) from exc

    try:
        columns, rows = await read_csv_upload(file)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    inference = infer_column_types(rows, columns)

    try:
        prepared = validate_and_prepare_data(rank_config, rows, columns, inference)
    except RankingValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"errors": exc.errors},
        ) from exc

    if rank_config.method == "topsis":
        full_ranked_rows = rank_topsis(prepared)
    else:
        full_ranked_rows = rank_wsm(prepared)

    rows_removed_by_dedup = 0
    if rank_config.dedupe_by_entity_id:
        full_ranked_rows, rows_removed_by_dedup = _dedupe_ranked_rows_by_entity_id(full_ranked_rows)

    ranked_rows = full_ranked_rows
    if rank_config.top_k is not None:
        ranked_rows = ranked_rows[: rank_config.top_k]

    diagnostics = {
        "row_count_input": prepared.row_count_input,
        "row_count_ranked": len(prepared.matrix),
        "inferred_numeric_columns": prepared.inferred_numeric_columns,
        "inferred_categorical_columns": prepared.inferred_categorical_columns,
        "included_numeric_criteria": prepared.included_numeric_criteria,
        "included_categorical_criteria": prepared.included_categorical_criteria,
        "excluded_categorical_columns": prepared.excluded_categorical_columns,
        "dropped_columns": prepared.dropped_columns,
        "dedupe_by_entity_id": rank_config.dedupe_by_entity_id,
        "rows_removed_by_dedup": rows_removed_by_dedup,
        "normalized_weights": prepared.weights,
        "resolved_directions": prepared.directions,
        "id_column_used": prepared.id_column_used,
        "categorical_mode": rank_config.categorical_mode,
        "method": rank_config.method,
    }

    ranking_session = create_session(
        method=rank_config.method,
        criteria=prepared.criteria,
        matrix=prepared.matrix,
        row_indices=prepared.row_indices,
        ids=prepared.ids,
        results=full_ranked_rows,
        diagnostics=diagnostics,
        source_rows=prepared.source_rows,
    )

    return RankingResponse(
        session_id=ranking_session.session_id,
        method=rank_config.method,
        results=ranked_rows,
        diagnostics=diagnostics,
    )


@router.post("/explain", response_model=ExplainResponse)
def explain_ranking(payload: ExplainRequest) -> ExplainResponse:
    session = get_session(payload.session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"errors": [{"code": "session_not_found", "message": "Ranking session not found."}]},
        )

    try:
        explanation = build_shap_explanations(
            session,
            top_n=payload.top_n,
            sample_size=payload.sample_size,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"errors": [{"code": "explanation_failed", "message": str(exc)}]},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"errors": [{"code": "explanation_runtime_error", "message": str(exc)}]},
        ) from exc

    explanation_response = ExplainResponse(
        session_id=session.session_id,
        method=session.method,  # type: ignore[arg-type]
        surrogate_model=explanation.surrogate_model,
        surrogate_r2=explanation.surrogate_r2,
        global_feature_importance=explanation.global_feature_importance,  # type: ignore[arg-type]
        top_entity_explanations=explanation.top_entity_explanations,  # type: ignore[arg-type]
    )
    update_explanation_cache(payload.session_id, explanation_response.model_dump())
    return explanation_response


@router.post("/chat", response_model=ChatResponse)
def chat_with_ranking(payload: ChatRequest) -> ChatResponse:
    session = get_session(payload.session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"errors": [{"code": "session_not_found", "message": "Ranking session not found."}]},
        )

    answer, source_mode = generate_chat_answer(
        session=session,
        question=payload.question,
        max_rows_context=payload.max_rows_context,
    )
    append_chat_history(payload.session_id, payload.question, answer)

    return ChatResponse(
        session_id=payload.session_id,
        answer=answer,
        source_mode=source_mode,
    )


@router.get("/sessions", response_model=list[SessionSummary])
def get_previous_sessions(limit: int = Query(default=20, ge=1, le=100)) -> list[SessionSummary]:
    sessions = list_sessions(limit=limit)
    summaries: list[SessionSummary] = []

    for session in sessions:
        top_entity_id = None
        top_score = None
        if session.results:
            top_entity_id = session.results[0].get("entity_id")
            top_score = float(session.results[0].get("score", 0.0))

        summaries.append(
            SessionSummary(
                session_id=session.session_id,
                created_at=session.created_at,
                method=session.method,  # type: ignore[arg-type]
                criteria=session.criteria,
                row_count=len(session.results),
                top_entity_id=top_entity_id,
                top_score=top_score,
            )
        )

    return summaries


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
def get_session_details(
    session_id: str,
    top_k: int = Query(default=50, ge=1, le=5000),
) -> SessionDetailResponse:
    session = get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"errors": [{"code": "session_not_found", "message": "Ranking session not found."}]},
        )

    return SessionDetailResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        method=session.method,  # type: ignore[arg-type]
        criteria=session.criteria,
        diagnostics=session.diagnostics,  # type: ignore[arg-type]
        results=session.results[:top_k],  # type: ignore[arg-type]
        has_explanation_cache=session.explanation_cache is not None,
        chat_history=session.chat_history,
    )
