from app.services.weight_adjustment import (
    initialize_metric_weights,
    rebalance_metric_weights,
)


def test_initialize_metric_weights_sums_to_100() -> None:
    weights = initialize_metric_weights(["a", "b", "c", "d"])
    assert sum(weights.values()) == 100
    assert set(weights) == {"a", "b", "c", "d"}


def test_rebalance_metric_weights_preserves_changed_metric_and_total() -> None:
    previous = {"a": 25, "b": 25, "c": 25, "d": 25}
    updated = rebalance_metric_weights(
        metrics=["a", "b", "c", "d"],
        previous_weights=previous,
        changed_metric="a",
        new_value=60,
        locked_metrics=set(),
    )

    assert updated["a"] == 60
    assert sum(updated.values()) == 100
    assert updated["b"] + updated["c"] + updated["d"] == 40


def test_rebalance_metric_weights_handles_sequential_changes() -> None:
    first = rebalance_metric_weights(
        metrics=["m1", "m2", "m3", "m4"],
        previous_weights={"m1": 25, "m2": 25, "m3": 25, "m4": 25},
        changed_metric="m1",
        new_value=50,
        locked_metrics=set(),
    )
    second = rebalance_metric_weights(
        metrics=["m1", "m2", "m3", "m4"],
        previous_weights=first,
        changed_metric="m2",
        new_value=30,
        locked_metrics={"m1"},
    )

    assert second["m1"] == 50
    assert second["m2"] == 30
    assert second["m3"] + second["m4"] == 20
    assert sum(second.values()) == 100
