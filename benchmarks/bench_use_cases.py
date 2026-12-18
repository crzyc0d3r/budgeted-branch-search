"""Offline benchmark harness comparing ExTS and fixed-width UCT across use cases.

Measures uncontaminated wall-clock latency (``time.perf_counter`` with setup
excluded and ``tracemalloc`` disabled during timing), isolated peak heap
allocation (``tracemalloc`` with ``reset_peak()``), multi-seed solution quality,
and budget scaling across all practical use cases.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from collections.abc import Callable, Sequence
from random import Random
from typing import Any

from budgetsearch.search import run as run_search
from use_cases import (
    gpu_cluster_placement,
    rag_pipeline_tuner,
    release_rollout_planner,
)
from use_cases._common import require_int, require_nonneg_int, require_pos_int

DEFAULT_RUNS = 15
DEFAULT_SEED = 7
DEFAULT_BUDGET = 64
QUALITY_EVAL_SEEDS = 10


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linearly interpolated percentile matching Scale.fit's (n-1)*q convention."""
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not (0.0 <= float(q) <= 1.0):
        raise ValueError("q must be in [0, 1]")
    rank = (len(sorted_values) - 1) * float(q)
    lo = math.floor(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    return float(sorted_values[lo] + (rank - lo) * (sorted_values[hi] - sorted_values[lo]))


def measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure incremental peak traced heap memory (KiB) for one execution of ``fn``."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base_current, _ = tracemalloc.get_traced_memory()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return round(max(0, peak_bytes - base_current) / 1024.0, 2)


def _time_policy(
    runner: Callable[[int], Any],
    runs: int,
    seed: int,
) -> dict[str, float]:
    """Warm up once, time ``runs`` seeded executions, and measure peak memory separately."""
    runner(seed)
    latencies_ms: list[float] = []
    for i in range(runs):
        t0 = time.perf_counter()
        runner(seed + i)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

    ordered = sorted(latencies_ms)
    mean_raw = sum(ordered) / len(ordered)
    p50_raw = percentile(ordered, 0.50)
    p95_raw = percentile(ordered, 0.95)
    ops_per_sec = 1000.0 / mean_raw if mean_raw > 0.0 else 0.0
    peak_kb = measure_peak_memory_kb(lambda: runner(seed))

    return {
        "mean_ms": round(mean_raw, 4),
        "p50_ms": round(p50_raw, 4),
        "p95_ms": round(p95_raw, 4),
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": peak_kb,
    }


def _build_use_case_harnesses() -> list[dict[str, Any]]:
    """Pre-initialize deterministic scenarios once outside timed loops."""
    gpu_scenario = gpu_cluster_placement.default_scenario()
    rollout_scenario = release_rollout_planner.default_scenario()
    rag_scenario = rag_pipeline_tuner.default_scenario()

    return [
        {
            "slug": gpu_cluster_placement.SLUG,
            "title": gpu_cluster_placement.TITLE,
            "initial": gpu_scenario.initial_plan,
            "propose": lambda plan, rng, sc=gpu_scenario: gpu_cluster_placement.propose_placement(plan, rng, sc),
            "score": lambda plan, sc=gpu_scenario: gpu_cluster_placement.validate_placement(plan, sc),
        },
        {
            "slug": release_rollout_planner.SLUG,
            "title": release_rollout_planner.TITLE,
            "initial": rollout_scenario.initial_plan,
            "propose": lambda plan, rng, sc=rollout_scenario: release_rollout_planner.propose_rollout(plan, rng, sc),
            "score": lambda plan, sc=rollout_scenario: release_rollout_planner.validate_rollout(plan, sc),
        },
        {
            "slug": rag_pipeline_tuner.SLUG,
            "title": rag_pipeline_tuner.TITLE,
            "initial": rag_scenario.initial_plan,
            "propose": lambda plan, rng: rag_pipeline_tuner.propose_pipeline(plan, rng),
            "score": lambda plan, sc=rag_scenario: rag_pipeline_tuner.validate_pipeline(plan, sc),
        },
    ]


def _evaluate_quality_panel(
    initial: Any,
    propose: Callable[[Any, Random], Any],
    score: Callable[[Any], float | None],
    budget: int,
    seed: int,
    num_seeds: int,
) -> dict[str, Any]:
    """Compare ExTS and fixed-width UCT deterministically over ``num_seeds`` seeds."""
    exts_scores: list[float] = []
    uct_scores: list[float] = []
    exts_invalids: list[float] = []
    uct_invalids: list[float] = []
    exts_depths: list[int] = []
    uct_depths: list[int] = []
    exts_wins = 0
    uct_wins = 0
    ties = 0
    initial_score = 0.0

    for offset in range(num_seeds):
        s = seed + offset
        e_res = run_search(budget=budget, seed=s, baseline=False, initial=initial, propose=propose, score=score)
        u_res = run_search(budget=budget, seed=s, baseline=True, initial=initial, propose=propose, score=score)
        e_rep = e_res.report(include_trace=False)
        u_rep = u_res.report(include_trace=False)

        initial_score = float(e_rep["initial_score"])
        e_best = float(e_rep["best_score"])
        u_best = float(u_rep["best_score"])
        exts_scores.append(e_best)
        uct_scores.append(u_best)
        exts_invalids.append(float(e_rep["invalid_fraction"]))
        uct_invalids.append(float(u_rep["invalid_fraction"]))
        exts_depths.append(int(e_rep["max_depth"]))
        uct_depths.append(int(u_rep["max_depth"]))

        if e_best > u_best + 1e-9:
            exts_wins += 1
        elif u_best > e_best + 1e-9:
            uct_wins += 1
        else:
            ties += 1

    exts_mean = sum(exts_scores) / num_seeds
    uct_mean = sum(uct_scores) / num_seeds
    return {
        "budget": budget,
        "eval_seeds": num_seeds,
        "validation_calls_per_policy": budget + 1,
        "initial_score": round(initial_score, 6),
        "exts_mean_best_score": round(exts_mean, 6),
        "uct_mean_best_score": round(uct_mean, 6),
        "exts_mean_gain": round(exts_mean - initial_score, 6),
        "uct_mean_gain": round(uct_mean - initial_score, 6),
        "mean_delta_exts_minus_uct": round(exts_mean - uct_mean, 6),
        "exts_wins": exts_wins,
        "uct_wins": uct_wins,
        "ties": ties,
        "exts_mean_invalid_fraction": round(sum(exts_invalids) / num_seeds, 6),
        "uct_mean_invalid_fraction": round(sum(uct_invalids) / num_seeds, 6),
        "exts_mean_max_depth": round(sum(exts_depths) / num_seeds, 3),
        "uct_mean_max_depth": round(sum(uct_depths) / num_seeds, 3),
    }


def _scaling_budgets(budget: int) -> list[int]:
    if budget == 0:
        return [0]
    low = max(1, budget // 2)
    high = max(budget + 16, (budget * 3) // 2)
    return sorted({low, budget, high})


def run_benchmarks(
    runs: int = DEFAULT_RUNS,
    seed: int = DEFAULT_SEED,
    budget: int = DEFAULT_BUDGET,
) -> dict[str, Any]:
    """Run performance and multi-seed quality benchmarks across all use cases."""
    runs = require_pos_int(runs, "runs")
    seed = require_int(seed, "seed")
    budget = require_nonneg_int(budget, "budget")

    harnesses = _build_use_case_harnesses()
    entries: list[dict[str, Any]] = []
    scale_budgets = _scaling_budgets(budget)

    for h in harnesses:
        initial = h["initial"]
        propose = h["propose"]
        score = h["score"]

        exts_timing = _time_policy(
            lambda s, init=initial, prop=propose, sc=score: run_search(
                budget=budget, seed=s, baseline=False, initial=init, propose=prop, score=sc
            ),
            runs=runs,
            seed=seed,
        )
        uct_timing = _time_policy(
            lambda s, init=initial, prop=propose, sc=score: run_search(
                budget=budget, seed=s, baseline=True, initial=init, propose=prop, score=sc
            ),
            runs=runs,
            seed=seed,
        )

        quality = _evaluate_quality_panel(
            initial=initial,
            propose=propose,
            score=score,
            budget=budget,
            seed=seed,
            num_seeds=QUALITY_EVAL_SEEDS,
        )
        scaling = [
            dict(quality)
            if b == budget
            else _evaluate_quality_panel(
                initial=initial,
                propose=propose,
                score=score,
                budget=b,
                seed=seed,
                num_seeds=QUALITY_EVAL_SEEDS,
            )
            for b in scale_budgets
        ]
        quality["budget_scaling"] = scaling
        latency_ratio = (
            round(exts_timing["mean_ms"] / uct_timing["mean_ms"], 4)
            if uct_timing["mean_ms"] > 0.0
            else 0.0
        )

        entries.append(
            {
                "slug": h["slug"],
                "title": h["title"],
                "runs": runs,
                "budget": budget,
                "seed": seed,
                "measured_operation": f"ExTS single-policy search (budget={budget}, fixture pre-initialized)",
                "mean_ms": exts_timing["mean_ms"],
                "p50_ms": exts_timing["p50_ms"],
                "p95_ms": exts_timing["p95_ms"],
                "ops_per_sec": exts_timing["ops_per_sec"],
                "peak_memory_kb": exts_timing["peak_memory_kb"],
                "uct_timing": uct_timing,
                "latency_ratio_exts_to_uct": latency_ratio,
                "quality_metrics": quality,
            }
        )

    return {
        "config": {
            "runs": runs,
            "seed": seed,
            "budget": budget,
            "quality_eval_seeds": QUALITY_EVAL_SEEDS,
            "scaling_budgets": scale_budgets,
        },
        "benchmarks": entries,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.bench_use_cases",
        description="Benchmark ExTS and UCT across practical budgetsearch use cases.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help=f"Timed iterations per policy per use case (default: {DEFAULT_RUNS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Base RNG seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_BUDGET,
        help=f"Refinement attempt budget per search call (default: {DEFAULT_BUDGET}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.runs <= 0:
        parser.error("--runs must be positive")
    if args.budget < 0:
        parser.error("--budget must be nonnegative")

    payload = run_benchmarks(runs=args.runs, seed=args.seed, budget=args.budget)
    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(
        f"Benchmark config: runs={args.runs}, budget={args.budget}, "
        f"seed={args.seed}, quality_seeds={QUALITY_EVAL_SEEDS}"
    )
    print(
        f"{'Use Case':28} {'ExTS ms':>9} {'p95 ms':>9} {'UCT ms':>9} "
        f"{'Peak KiB':>9} {'ExTS Avg':>9} {'UCT Avg':>9} {'W/L/T':>9}"
    )
    print("-" * 98)
    for b in payload["benchmarks"]:
        q = b["quality_metrics"]
        wlt = f"{q['exts_wins']}/{q['uct_wins']}/{q['ties']}"
        print(
            f"{b['slug']:28} {b['mean_ms']:9.3f} {b['p95_ms']:9.3f} "
            f"{b['uct_timing']['mean_ms']:9.3f} {b['peak_memory_kb']:9.2f} "
            f"{q['exts_mean_best_score']:9.2f} {q['uct_mean_best_score']:9.2f} {wlt:>9}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
