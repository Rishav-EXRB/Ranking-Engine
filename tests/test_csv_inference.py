from app.services.csv_inference import build_validation_hints, infer_column_types, suggest_id_column, unique_counts


def test_infer_column_types_and_id_suggestion() -> None:
    rows = [
        {"id": "A1", "revenue": "100", "cost": "10", "segment": "gold"},
        {"id": "A2", "revenue": "80", "cost": "20", "segment": "silver"},
        {"id": "A3", "revenue": "95", "cost": "15", "segment": "bronze"},
    ]
    columns = ["id", "revenue", "cost", "segment"]

    inference = infer_column_types(rows, columns)

    assert set(inference["numeric_columns"]) == {"revenue", "cost"}
    assert set(inference["categorical_columns"]) == {"id", "segment"}

    suggested_id = suggest_id_column(rows, columns, inference["numeric_columns"])
    assert suggested_id == "id"


def test_unique_counts_and_hints() -> None:
    rows = [
        {"id": "X1", "time_between": "5", "region": "NA"},
        {"id": "X2", "time_between": "5", "region": "EU"},
        {"id": "X3", "time_between": "5", "region": "APAC"},
    ]
    columns = ["id", "time_between", "region"]

    counts = unique_counts(rows, columns)
    assert counts == {"id": 3, "time_between": 1, "region": 3}

    hints = build_validation_hints(rows, ["time_between"], ["id", "region"])
    assert "time_between" in hints["constant_numeric_columns"]
    assert "time_between" in hints["suggested_cost_columns"]
