"""Practical engineering use cases built on budgetsearch."""
from __future__ import annotations

from typing import Any

from . import gpu_cluster_placement, rag_pipeline_tuner, release_rollout_planner
from ._common import require_int, require_nonneg_int

USE_CASE_MODULES = (
    gpu_cluster_placement,
    release_rollout_planner,
    rag_pipeline_tuner,
)

USE_CASE_REGISTRY = {mod.SLUG: mod for mod in USE_CASE_MODULES}


def run_all_use_cases(
    budget: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Execute all registered practical use cases and return a structured payload."""
    if budget is not None:
        require_nonneg_int(budget, "budget")
    if seed is not None:
        require_int(seed, "seed")

    entries: list[dict[str, Any]] = []
    for mod in USE_CASE_MODULES:
        kwargs: dict[str, Any] = {}
        if budget is not None:
            kwargs["budget"] = budget
        if seed is not None:
            kwargs["seed"] = seed
        entries.append(mod.run_use_case(**kwargs))
    return {"use_cases": entries}


__all__ = [
    "USE_CASE_MODULES",
    "USE_CASE_REGISTRY",
    "gpu_cluster_placement",
    "rag_pipeline_tuner",
    "release_rollout_planner",
    "run_all_use_cases",
]
