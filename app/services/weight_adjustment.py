from __future__ import annotations

import math


def distribute_integer_weights(source_weights: dict[str, float], total: int = 100) -> dict[str, int]:
    if not source_weights:
        return {}

    keys = list(source_weights.keys())
    safe_total = max(0, int(total))
    positive_sum = sum(max(0.0, float(value)) for value in source_weights.values())

    if positive_sum <= 0:
        base = safe_total // len(keys)
        remainder = safe_total % len(keys)
        return {
            key: base + (1 if idx < remainder else 0)
            for idx, key in enumerate(keys)
        }

    raw_allocations: dict[str, float] = {}
    floored: dict[str, int] = {}
    for key in keys:
        raw_value = safe_total * max(0.0, float(source_weights[key])) / positive_sum
        raw_allocations[key] = raw_value
        floored[key] = int(math.floor(raw_value))

    assigned = sum(floored.values())
    remainder = safe_total - assigned

    ranked_remainders = sorted(
        keys,
        key=lambda key: (raw_allocations[key] - floored[key], source_weights[key], key),
        reverse=True,
    )

    for key in ranked_remainders[:remainder]:
        floored[key] += 1

    return floored


def initialize_metric_weights(
    metrics: list[str],
    existing_weights: dict[str, float] | None = None,
    total: int = 100,
) -> dict[str, int]:
    if not metrics:
        return {}

    source = {
        metric: float(existing_weights.get(metric, 0.0)) if existing_weights else 0.0
        for metric in metrics
    }

    if sum(source.values()) <= 0:
        source = {metric: 1.0 for metric in metrics}

    return distribute_integer_weights(source, total=total)


def rebalance_metric_weights(
    metrics: list[str],
    previous_weights: dict[str, float],
    changed_metric: str,
    new_value: float,
    locked_metrics: set[str] | None = None,
    total: int = 100,
) -> dict[str, int]:
    if not metrics:
        return {}

    if changed_metric not in metrics:
        return initialize_metric_weights(metrics, previous_weights, total=total)

    if len(metrics) == 1:
        return {changed_metric: total}

    bounded_value = max(0, min(int(round(new_value)), total))
    active_locked = {metric for metric in (locked_metrics or set()) if metric in metrics}
    active_locked.add(changed_metric)

    adjustable_metrics = [metric for metric in metrics if metric not in active_locked]
    fixed_weights = {
        metric: bounded_value if metric == changed_metric else int(round(previous_weights.get(metric, 0.0)))
        for metric in active_locked
    }

    remaining = total - sum(fixed_weights.values())

    if remaining < 0:
        other_fixed = {
            metric: value
            for metric, value in fixed_weights.items()
            if metric != changed_metric
        }
        scaled_other_fixed = distribute_integer_weights(other_fixed, total=max(0, total - bounded_value))
        fixed_weights = {changed_metric: bounded_value, **scaled_other_fixed}
        adjustable_metrics = []
        remaining = total - sum(fixed_weights.values())

    adjustable_source = {
        metric: float(previous_weights.get(metric, 0.0))
        for metric in adjustable_metrics
    }
    redistributed = distribute_integer_weights(adjustable_source, total=remaining)
    updated = {**fixed_weights, **redistributed}

    # Keep deterministic order and guarantee every metric is present.
    return {metric: int(updated.get(metric, 0)) for metric in metrics}
