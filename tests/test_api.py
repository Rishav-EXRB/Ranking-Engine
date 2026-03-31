import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _post_rank(csv_text: str, config: dict):
    files = {"file": ("sample.csv", csv_text, "text/csv")}
    data = {"config": json.dumps(config)}
    return client.post("/rank", files=files, data=data)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["session_storage"] in {"memory", "redis"}


def test_analyze_endpoint_returns_inference() -> None:
    csv_text = "id,profit,cost,segment\nA,80,20,silver\nB,90,50,gold\nC,70,10,bronze\n"
    files = {"file": ("sample.csv", csv_text, "text/csv")}

    response = client.post("/analyze", files=files)
    assert response.status_code == 200
    body = response.json()

    assert body["row_count"] == 3
    assert set(body["inferred_numeric_columns"]) == {"profit", "cost"}
    assert set(body["inferred_categorical_columns"]) == {"id", "segment"}
    assert body["suggested_id_column"] == "id"


def test_rank_drop_mode_excludes_categorical() -> None:
    csv_text = "id,profit,cost,segment\nA,80,20,silver\nB,90,50,gold\nC,70,10,bronze\n"
    config = {
        "method": "wsm",
        "criteria": {"numeric": ["profit", "cost"], "categorical": ["segment"]},
        "weights": {"numeric": {"profit": 0.7, "cost": 0.3}, "categorical": {}},
        "directions": {"profit": "benefit", "cost": "cost"},
        "categorical_mode": "drop",
        "dropped_columns": ["segment"],
        "top_k": 3,
    }

    response = _post_rank(csv_text, config)
    assert response.status_code == 200

    body = response.json()
    assert isinstance(body["session_id"], str) and body["session_id"]
    assert body["results"][0]["entity_id"] == "C"
    assert body["diagnostics"]["included_categorical_criteria"] == []
    assert "segment" in body["diagnostics"]["excluded_categorical_columns"]
    assert "segment" in body["diagnostics"]["dropped_columns"]


def test_rank_dedupes_duplicate_entity_ids() -> None:
    csv_text = (
        "title,profit,cost\n"
        "The Shawshank Redemption,90,20\n"
        "The Shawshank Redemption,88,18\n"
        "The Godfather,95,30\n"
        "The Godfather,92,28\n"
        "Pulp Fiction,80,25\n"
    )
    config = {
        "method": "wsm",
        "criteria": {"numeric": ["profit", "cost"], "categorical": []},
        "weights": {"numeric": {"profit": 0.6, "cost": 0.4}, "categorical": {}},
        "directions": {"profit": "benefit", "cost": "cost"},
        "categorical_mode": "drop",
        "id_column": "title",
        "dedupe_by_entity_id": True,
    }

    response = _post_rank(csv_text, config)
    assert response.status_code == 200
    body = response.json()

    entity_ids = [row["entity_id"] for row in body["results"]]
    assert len(entity_ids) == len(set(entity_ids))
    assert body["diagnostics"]["dedupe_by_entity_id"] is True
    assert body["diagnostics"]["rows_removed_by_dedup"] == 2


def test_rank_mapped_mode_includes_categorical() -> None:
    csv_text = "id,profit,cost,segment\nA,80,20,silver\nB,90,50,gold\nC,70,10,bronze\n"
    config = {
        "method": "wsm",
        "criteria": {"numeric": ["profit", "cost"], "categorical": ["segment"]},
        "weights": {
            "numeric": {"profit": 0.5, "cost": 0.2},
            "categorical": {"segment": 0.3},
        },
        "directions": {"profit": "benefit", "cost": "cost", "segment": "benefit"},
        "categorical_mode": "mapped",
        "categorical_mappings": {
            "segment": {"gold": 100, "silver": 60, "bronze": 30}
        },
    }

    response = _post_rank(csv_text, config)
    assert response.status_code == 200

    body = response.json()
    assert isinstance(body["session_id"], str) and body["session_id"]
    assert body["results"][0]["entity_id"] == "B"
    assert body["diagnostics"]["included_categorical_criteria"] == ["segment"]


def test_explain_and_chat_endpoints() -> None:
    csv_text = "id,profit,cost,segment\nA,80,20,silver\nB,90,50,gold\nC,70,10,bronze\n"
    config = {
        "method": "wsm",
        "criteria": {"numeric": ["profit", "cost"], "categorical": ["segment"]},
        "weights": {
            "numeric": {"profit": 0.5, "cost": 0.2},
            "categorical": {"segment": 0.3},
        },
        "directions": {"profit": "benefit", "cost": "cost", "segment": "benefit"},
        "categorical_mode": "mapped",
        "categorical_mappings": {
            "segment": {"gold": 100, "silver": 60, "bronze": 30}
        },
        "top_k": 3,
    }

    rank_response = _post_rank(csv_text, config)
    assert rank_response.status_code == 200
    session_id = rank_response.json()["session_id"]

    explain_response = client.post(
        "/explain",
        json={"session_id": session_id, "top_n": 2, "sample_size": 50},
    )
    assert explain_response.status_code == 200
    explain_body = explain_response.json()
    assert explain_body["session_id"] == session_id
    assert len(explain_body["global_feature_importance"]) == 3
    assert len(explain_body["top_entity_explanations"]) == 2

    chat_response = client.post(
        "/chat",
        json={"session_id": session_id, "question": "Who is top ranked and why?"},
    )
    assert chat_response.status_code == 200
    chat_body = chat_response.json()
    assert chat_body["session_id"] == session_id
    assert isinstance(chat_body["answer"], str) and chat_body["answer"]


def test_previous_run_endpoints() -> None:
    csv_text = "id,profit,cost\nA,80,20\nB,90,10\n"
    config = {
        "method": "topsis",
        "criteria": {"numeric": ["profit", "cost"], "categorical": []},
        "weights": {"numeric": {"profit": 0.6, "cost": 0.4}, "categorical": {}},
        "directions": {"profit": "benefit", "cost": "cost"},
        "categorical_mode": "drop",
        "top_k": 2,
    }

    rank_response = _post_rank(csv_text, config)
    assert rank_response.status_code == 200
    session_id = rank_response.json()["session_id"]

    sessions_response = client.get("/sessions", params={"limit": 10})
    assert sessions_response.status_code == 200
    sessions = sessions_response.json()
    assert any(item["session_id"] == session_id for item in sessions)

    detail_response = client.get(f"/sessions/{session_id}", params={"top_k": 2})
    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["session_id"] == session_id
    assert len(detail["results"]) == 2


def test_rank_fails_on_missing_selected_value() -> None:
    csv_text = "id,profit,cost\nA,80,20\nB,90,\n"
    config = {
        "method": "wsm",
        "criteria": {"numeric": ["profit", "cost"], "categorical": []},
        "weights": {"numeric": {"profit": 0.6, "cost": 0.4}, "categorical": {}},
        "directions": {"profit": "benefit", "cost": "cost"},
        "categorical_mode": "drop",
    }

    response = _post_rank(csv_text, config)
    assert response.status_code == 422

    body = response.json()
    codes = {error["code"] for error in body["detail"]["errors"]}
    assert "missing_or_non_numeric_value" in codes


def test_rank_fails_when_dropped_column_is_selected() -> None:
    csv_text = "id,profit,cost\nA,80,20\nB,90,10\n"
    config = {
        "method": "wsm",
        "criteria": {"numeric": ["profit"], "categorical": []},
        "weights": {"numeric": {"profit": 1.0}, "categorical": {}},
        "directions": {"profit": "benefit"},
        "categorical_mode": "drop",
        "dropped_columns": ["profit"],
    }

    response = _post_rank(csv_text, config)
    assert response.status_code == 422

    body = response.json()
    codes = {error["code"] for error in body["detail"]["errors"]}
    assert "dropped_column_selected" in codes


def test_end_to_end_with_workspace_csv_drop_and_mapped() -> None:
    csv_path = Path(__file__).resolve().parents[1] / "sales_and_customer_insights.csv"
    assert csv_path.exists(), "Expected sample CSV file missing in workspace root"

    file_bytes = csv_path.read_bytes()

    drop_config = {
        "method": "topsis",
        "criteria": {
            "numeric": [
                "Purchase_Frequency",
                "Average_Order_Value",
                "Time_Between_Purchases",
                "Churn_Probability",
                "Lifetime_Value",
            ],
            "categorical": [],
        },
        "weights": {
            "numeric": {
                "Purchase_Frequency": 0.2,
                "Average_Order_Value": 0.2,
                "Time_Between_Purchases": 0.2,
                "Churn_Probability": 0.2,
                "Lifetime_Value": 0.2,
            },
            "categorical": {},
        },
        "directions": {
            "Purchase_Frequency": "benefit",
            "Average_Order_Value": "benefit",
            "Time_Between_Purchases": "cost",
            "Churn_Probability": "cost",
            "Lifetime_Value": "benefit",
        },
        "categorical_mode": "drop",
        "top_k": 15,
    }

    files = {"file": ("sales_and_customer_insights.csv", file_bytes, "text/csv")}
    response_drop = client.post("/rank", files=files, data={"config": json.dumps(drop_config)})
    assert response_drop.status_code == 200
    body_drop = response_drop.json()
    assert len(body_drop["results"]) == 15
    assert body_drop["diagnostics"]["categorical_mode"] == "drop"

    mapped_config = {
        "method": "wsm",
        "criteria": {
            "numeric": ["Purchase_Frequency", "Average_Order_Value", "Lifetime_Value"],
            "categorical": ["Season"],
        },
        "weights": {
            "numeric": {
                "Purchase_Frequency": 0.3,
                "Average_Order_Value": 0.3,
                "Lifetime_Value": 0.2,
            },
            "categorical": {"Season": 0.2},
        },
        "directions": {
            "Purchase_Frequency": "benefit",
            "Average_Order_Value": "benefit",
            "Lifetime_Value": "benefit",
            "Season": "benefit",
        },
        "categorical_mode": "mapped",
        "categorical_mappings": {
            "Season": {
                "Winter": 80,
                "Summer": 70,
                "Spring": 60,
                "Fall": 65,
            }
        },
        "top_k": 10,
    }

    files = {"file": ("sales_and_customer_insights.csv", file_bytes, "text/csv")}
    response_mapped = client.post("/rank", files=files, data={"config": json.dumps(mapped_config)})
    assert response_mapped.status_code == 200
    body_mapped = response_mapped.json()
    assert len(body_mapped["results"]) == 10
    assert body_mapped["diagnostics"]["included_categorical_criteria"] == ["Season"]
