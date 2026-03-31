from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RankingSession:
    session_id: str
    created_at: float
    method: str
    criteria: list[str]
    matrix: list[list[float]]
    row_indices: list[int]
    ids: list[str]
    results: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    source_rows: list[dict[str, str]]
    scores_by_row_index: dict[int, float]
    explanation_cache: dict[str, Any] | None = None
    chat_history: list[dict[str, str]] = field(default_factory=list)


_lock = threading.Lock()
_sessions: dict[str, RankingSession] = {}

_REDIS_URL = os.getenv("REDIS_URL", "").strip()
_SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "604800"))
_SESSION_INDEX_LIMIT = int(os.getenv("SESSION_INDEX_LIMIT", "1000"))

_REDIS_ENABLED = False
_redis_client: Any = None

if _REDIS_URL:
    try:
        import redis

        _redis_client = redis.Redis.from_url(_REDIS_URL, decode_responses=True)
        _redis_client.ping()
        _REDIS_ENABLED = True
    except Exception:
        _REDIS_ENABLED = False
        _redis_client = None


def _redis_session_key(session_id: str) -> str:
    return f"ranking_session:{session_id}"


def _redis_index_key() -> str:
    return "ranking_sessions:index"


def _serialize_session(session: RankingSession) -> str:
    payload = asdict(session)
    payload["scores_by_row_index"] = {
        str(row_idx): score for row_idx, score in session.scores_by_row_index.items()
    }
    return json.dumps(payload, ensure_ascii=True)


def _deserialize_session(payload: str) -> RankingSession:
    data = json.loads(payload)
    data["scores_by_row_index"] = {
        int(row_idx): float(score)
        for row_idx, score in data.get("scores_by_row_index", {}).items()
    }
    return RankingSession(**data)


def _save_session(session: RankingSession) -> None:
    serialized = _serialize_session(session)

    if _REDIS_ENABLED and _redis_client is not None:
        key = _redis_session_key(session.session_id)
        _redis_client.setex(key, _SESSION_TTL_SECONDS, serialized)
        _redis_client.zadd(_redis_index_key(), {session.session_id: session.created_at})

        index_size = int(_redis_client.zcard(_redis_index_key()))
        overflow = index_size - _SESSION_INDEX_LIMIT
        if overflow > 0:
            _redis_client.zremrangebyrank(_redis_index_key(), 0, overflow - 1)
        return

    with _lock:
        _sessions[session.session_id] = session


def _load_session(session_id: str) -> RankingSession | None:
    if _REDIS_ENABLED and _redis_client is not None:
        payload = _redis_client.get(_redis_session_key(session_id))
        if not payload:
            _redis_client.zrem(_redis_index_key(), session_id)
            return None
        return _deserialize_session(payload)

    with _lock:
        return _sessions.get(session_id)


def get_storage_mode() -> str:
    return "redis" if _REDIS_ENABLED else "memory"


def create_session(
    *,
    method: str,
    criteria: list[str],
    matrix: list[list[float]],
    row_indices: list[int],
    ids: list[str],
    results: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    source_rows: list[dict[str, str]],
) -> RankingSession:
    session_id = str(uuid.uuid4())
    scores_by_row_index = {
        int(result["row_index"]): float(result["score"])
        for result in results
    }

    session = RankingSession(
        session_id=session_id,
        created_at=time.time(),
        method=method,
        criteria=criteria,
        matrix=matrix,
        row_indices=row_indices,
        ids=ids,
        results=results,
        diagnostics=diagnostics,
        source_rows=source_rows,
        scores_by_row_index=scores_by_row_index,
    )
    _save_session(session)
    return session


def get_session(session_id: str) -> RankingSession | None:
    return _load_session(session_id)


def list_sessions(limit: int = 20) -> list[RankingSession]:
    safe_limit = max(1, min(limit, 200))

    if _REDIS_ENABLED and _redis_client is not None:
        session_ids = _redis_client.zrevrange(_redis_index_key(), 0, safe_limit * 4)
        sessions: list[RankingSession] = []

        for session_id in session_ids:
            session = _load_session(str(session_id))
            if session is None:
                continue
            sessions.append(session)
            if len(sessions) >= safe_limit:
                break

        return sessions

    with _lock:
        sessions = sorted(_sessions.values(), key=lambda item: item.created_at, reverse=True)
        return sessions[:safe_limit]


def update_explanation_cache(session_id: str, explanation: dict[str, Any]) -> None:
    session = _load_session(session_id)
    if session is None:
        return

    session.explanation_cache = explanation
    _save_session(session)


def append_chat_history(session_id: str, user_text: str, assistant_text: str) -> None:
    session = _load_session(session_id)
    if session is None:
        return

    session.chat_history.append({"role": "user", "text": user_text})
    session.chat_history.append({"role": "assistant", "text": assistant_text})

    if len(session.chat_history) > 20:
        session.chat_history = session.chat_history[-20:]

    _save_session(session)
