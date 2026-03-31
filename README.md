# Generic CSV MCDM Ranking Backend

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Run backend

```bash
python3 -m uvicorn app.main:app --reload
```

## Run Streamlit frontend

```bash
python3 -m streamlit run streamlit_app.py
```

## Endpoints

- `GET /health`
- `POST /analyze` (multipart form with `file`)
- `POST /rank` (multipart form with `file` and `config` JSON string)
- `POST /explain` (JSON: `session_id`, `top_n`, `sample_size`) for SHAP-based explanations
- `POST /chat` (JSON: `session_id`, `question`, `max_rows_context`) for ranking chatbot
- `GET /sessions?limit=20` list previous ranking runs
- `GET /sessions/{session_id}?top_k=50` fetch stored run results and diagnostics

## Example `config`

```json
{
  "method": "topsis",
  "criteria": {
    "numeric": ["Purchase_Frequency", "Average_Order_Value", "Lifetime_Value"],
    "categorical": ["Season"]
  },
  "weights": {
    "numeric": {
      "Purchase_Frequency": 0.4,
      "Average_Order_Value": 0.3,
      "Lifetime_Value": 0.2
    },
    "categorical": {
      "Season": 0.1
    }
  },
  "directions": {
    "Purchase_Frequency": "benefit",
    "Average_Order_Value": "benefit",
    "Lifetime_Value": "benefit",
    "Season": "benefit"
  },
  "categorical_mode": "mapped",
  "categorical_mappings": {
    "Season": {
      "Winter": 80,
      "Summer": 70,
      "Spring": 60,
      "Fall": 65
    }
  },
  "dropped_columns": ["Transaction_ID", "Launch_Date"],
  "dedupe_by_entity_id": true,
  "id_column": "Customer_ID",
  "top_k": 20
}
```

## Session-based workflow

1. Call `/rank` and capture returned `session_id`.
2. Use that `session_id` with `/explain` to generate SHAP explanations.
3. Use that `session_id` with `/chat` to ask ranking questions.
4. Reopen previous runs using `/sessions` and `/sessions/{session_id}`.

## Persistence (Redis)

- By default, sessions are stored in in-memory fallback.
- To persist across backend restarts, configure Redis:

```bash
export REDIS_URL="redis://localhost:6379/0"
export SESSION_TTL_SECONDS=604800
export SESSION_INDEX_LIMIT=1000
python3 -m uvicorn app.main:app --reload
```

- `GET /health` now includes `session_storage` showing `redis` or `memory`.

## LLM (LangChain + Replicate)

- Backend uses `langchain-community` `Replicate` integration for chat answers.
- Set environment variables before running backend:

```bash
export REPLICATE_API_TOKEN="your_token_here"
export REPLICATE_MODEL="meta/meta-llama-3-70b-instruct"
python3 -m uvicorn app.main:app --reload
```

- If token/model are not configured, chatbot falls back to local deterministic responses.

## Frontend capabilities

- User-specific variable weights (numeric and categorical).
- Slider-based weights that always rebalance automatically to 100% across selected metrics.
- Explicit `dropped_columns` selector so unwanted columns do not affect ranking.
- Optional `dedupe_by_entity_id` to keep only the best-ranked row for each entity id.
- Direction control (`benefit` vs `cost`) per selected criterion.
- Categorical mapping UI for `mapped` mode.
- SHAP explainability panel with global feature impact + per-entity contributors.
- Chatbot panel grounded in session rankings and SHAP context.
- Previous-runs panel to load and inspect stored sessions.
