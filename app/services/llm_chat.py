from __future__ import annotations

import json
import os
from typing import Any

from langchain_community.llms import Replicate

from app.services.session_store import RankingSession


def _local_fallback_answer(session: RankingSession, question: str, max_rows_context: int) -> str:
    top_rows = session.results[: min(max_rows_context, len(session.results))]
    if not top_rows:
        return "No ranking rows are available in this session."

    question_lower = question.lower()
    top_preview = [
        {
            "rank": row["rank"],
            "entity_id": row["entity_id"],
            "score": row["score"],
        }
        for row in top_rows[:5]
    ]

    if any(token in question_lower for token in ["top", "best", "highest"]):
        return (
            "Top ranked entities are: "
            + ", ".join(
                f"#{item['rank']} {item['entity_id']} (score={item['score']:.4f})"
                for item in top_preview
            )
            + "."
        )

    if any(token in question_lower for token in ["why", "reason", "explain"]):
        importance = session.explanation_cache.get("global_feature_importance", []) if session.explanation_cache else []
        if importance:
            top_features = ", ".join(
                f"{item['feature']} ({item['mean_abs_shap']})" for item in importance[:3]
            )
            return (
                "Using the available SHAP summary, the strongest global drivers are "
                f"{top_features}."
            )

    return (
        "I can answer ranking questions for this session. "
        f"Current top entity is {top_rows[0]['entity_id']} with score {top_rows[0]['score']:.4f}."
    )


def generate_chat_answer(
    *,
    session: RankingSession,
    question: str,
    max_rows_context: int = 15,
) -> tuple[str, str]:
    top_rows = session.results[: min(max_rows_context, len(session.results))]
    top_rows_context = [
        {
            "rank": row["rank"],
            "entity_id": row["entity_id"],
            "score": row["score"],
            "criteria_values": row["criteria_values"],
        }
        for row in top_rows
    ]

    explanation_context: dict[str, Any] | None = session.explanation_cache

    token = os.getenv("REPLICATE_API_TOKEN")
    model_name = os.getenv("REPLICATE_MODEL", "meta/meta-llama-3-70b-instruct")

    if not token:
        fallback = _local_fallback_answer(session, question, max_rows_context)
        return fallback, "fallback_no_replicate_token"

    system_prompt = (
        "You are a ranking analytics assistant. "
        "Answer only based on ranking diagnostics, top ranked rows, and SHAP explanation context provided. "
        "If the user asks for information outside provided context, state that clearly. "
        "Keep answers concise and actionable."
    )

    prompt_payload = {
        "system": system_prompt,
        "question": question,
        "ranking_diagnostics": session.diagnostics,
        "top_rows": top_rows_context,
        "shap_summary": explanation_context,
        "recent_chat": session.chat_history[-6:],
    }

    prompt = (
        "Use this JSON context to answer the user question:\n"
        + json.dumps(prompt_payload, ensure_ascii=True)
        + "\n\nAnswer:"
    )

    try:
        llm = Replicate(
            model=model_name,
            replicate_api_token=token,
            prompt_key="prompt",
            input={
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": 700,
            },
        )
        answer = llm.invoke(prompt)
        answer_text = str(answer).strip()
        if not answer_text:
            answer_text = _local_fallback_answer(session, question, max_rows_context)
            return answer_text, "fallback_empty_llm_response"

        return answer_text, "langchain_replicate"
    except Exception:
        fallback = _local_fallback_answer(session, question, max_rows_context)
        return fallback, "fallback_llm_error"
