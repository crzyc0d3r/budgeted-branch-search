"""Shared validation and search-tree telemetry helpers for practical use cases."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from budgetsearch.policy import Scale, capacity
from budgetsearch.search import Result


def require_int(value: Any, name: str) -> int:
    """Require an exact integer (rejecting bools and floats)."""
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def require_nonneg_int(value: Any, name: str) -> int:
    """Require an exact nonnegative integer."""
    parsed = require_int(value, name)
    if parsed < 0:
        raise ValueError(f"{name} must be nonnegative")
    return parsed


def require_pos_int(value: Any, name: str) -> int:
    """Require an exact positive integer."""
    parsed = require_int(value, name)
    if parsed <= 0:
        raise ValueError(f"{name} must be positive")
    return parsed


def require_finite_float(value: Any, name: str) -> float:
    """Require a finite numeric value (rejecting bools, NaN, and infinities)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def require_pos_float(value: Any, name: str) -> float:
    """Require a strictly positive finite numeric value."""
    parsed = require_finite_float(value, name)
    if parsed <= 0.0:
        raise ValueError(f"{name} must be positive")
    return parsed


def summarize_search_result(result: Result) -> dict[str, Any]:
    """Extract policy-level metrics and Scale/capacity diagnostics from a search Result."""
    report = result.report(include_trace=False)
    scale = Scale.fit([node.score for node in result.nodes])
    root = result.nodes[0]
    reasons: Counter[str] = Counter()
    for step in result.trace:
        for decision in step["decisions"]:
            reasons[decision["reason"]] += 1

    return {
        "policy": report["policy"],
        "attempts": report["attempts"],
        "validation_calls": report["validation_calls"],
        "valid_expansions": root.hits,
        "invalid_fraction": round(report["invalid_fraction"], 6),
        "max_depth": report["max_depth"],
        "tree_nodes": len(result.nodes),
        "initial_score": round(float(report["initial_score"]), 6),
        "best_score": round(float(report["best_score"]), 6),
        "score_gain": round(float(report["best_score"] - report["initial_score"]), 6),
        "best_path": list(report["best_path"]),
        "root_capacity": capacity(root, scale),
        "scale": {
            "low": round(scale.low, 6),
            "high": round(scale.high, 6),
            "q25": round(scale.q25, 6),
            "q75": round(scale.q75, 6),
        },
        "decision_counts": {k: reasons[k] for k in sorted(reasons)},
    }
