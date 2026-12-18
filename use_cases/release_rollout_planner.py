"""Constrained canary release wave scheduling using budgeted branch search.

Schedules interdependent backend service deployments across maintenance windows
and deployment tracks (canary, blue-green, rolling) subject to DAG bake-time
precedence, service blackout windows, on-call squad exclusivity, per-track
controller limits, and per-window blast-radius caps.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from random import Random
from typing import Any, NamedTuple, Sequence

from budgetsearch.policy import Scale, capacity
from budgetsearch.search import run as run_search

from ._common import (
    require_finite_float,
    require_int,
    require_nonneg_int,
    require_pos_float,
    require_pos_int,
    summarize_search_result,
)

SLUG = "release_rollout_planner"
TITLE = "Canary Release Wave Scheduler"
SUMMARY = (
    "Schedule interdependent production rollouts across deployment tracks and "
    "maintenance windows under DAG precedence, blackout freezes, squad limits, "
    "and blast-radius caps using ExTS vs UCT."
)

SCORE_BASE = 200.0
MAKESPAN_WEIGHT = 2.5
DRIFT_WEIGHT = 1.5
OVERHEAD_WEIGHT = 2.0
PEAK_RISK_WEIGHT = 2.0


class RolloutSlot(NamedTuple):
    """Immutable scheduled deployment wave for a single service."""

    service_id: str
    track: str
    start: int
    duration: int


RolloutPlan = tuple[RolloutSlot, ...]


@dataclass(frozen=True, slots=True)
class TrackSpec:
    """Deployment track risk attenuation, operational overhead, and concurrency cap."""

    track_id: str
    risk_multiplier: float
    overhead_penalty: float
    max_concurrent: int

    def __post_init__(self) -> None:
        if not isinstance(self.track_id, str) or not self.track_id.strip():
            raise ValueError("track_id must be a non-empty string")
        mult = require_pos_float(self.risk_multiplier, "risk_multiplier")
        if mult > 2.0:
            raise ValueError("risk_multiplier must be <= 2.0")
        overhead = require_finite_float(self.overhead_penalty, "overhead_penalty")
        if overhead < 0.0:
            raise ValueError("overhead_penalty must be nonnegative")
        require_pos_int(self.max_concurrent, "max_concurrent")


@dataclass(frozen=True, slots=True)
class RolloutService:
    """Service rollout duration, ownership squad, target window, risk, and blackouts."""

    service_id: str
    squad: str
    duration: int
    target_window: int
    priority: int
    base_risk: float
    allowed_tracks: tuple[str, ...]
    blackout_windows: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.service_id, str) or not self.service_id.strip():
            raise ValueError("service_id must be a non-empty string")
        if not isinstance(self.squad, str) or not self.squad.strip():
            raise ValueError("squad must be a non-empty string")
        require_pos_int(self.duration, "duration")
        require_nonneg_int(self.target_window, "target_window")
        require_pos_int(self.priority, "priority")
        require_pos_float(self.base_risk, "base_risk")

        if isinstance(self.allowed_tracks, (str, bytes)):
            raise ValueError("allowed_tracks must be a sequence of track IDs, not a bare string")
        tracks = tuple(self.allowed_tracks)
        if not tracks or not all(isinstance(t, str) and t.strip() for t in tracks):
            raise ValueError("allowed_tracks must be a non-empty sequence of strings")
        if len(set(tracks)) != len(tracks):
            raise ValueError("duplicate track in allowed_tracks")
        object.__setattr__(self, "allowed_tracks", tracks)

        blackouts = frozenset(require_nonneg_int(w, "blackout_window") for w in self.blackout_windows)
        object.__setattr__(self, "blackout_windows", blackouts)


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    """Directed precedence rule requiring upstream rollout plus bake time before downstream."""

    upstream: str
    downstream: str
    bake_windows: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.upstream, str) or not self.upstream.strip():
            raise ValueError("upstream must be a non-empty string")
        if not isinstance(self.downstream, str) or not self.downstream.strip():
            raise ValueError("downstream must be a non-empty string")
        if self.upstream == self.downstream:
            raise ValueError("dependency edge cannot be a self-loop")
        require_nonneg_int(self.bake_windows, "bake_windows")


@dataclass(frozen=True, slots=True)
class RolloutScenario:
    """Immutable specification of a multi-service canary rollout planning scenario."""

    horizon: int
    max_concurrent_risk: float
    tracks: tuple[TrackSpec, ...]
    services: tuple[RolloutService, ...]
    dependencies: tuple[DependencyEdge, ...]
    initial_plan: RolloutPlan

    def __post_init__(self) -> None:
        require_pos_int(self.horizon, "horizon")
        require_pos_float(self.max_concurrent_risk, "max_concurrent_risk")

        tracks = tuple(self.tracks)
        services = tuple(self.services)
        dependencies = tuple(self.dependencies)
        initial_plan = tuple(self.initial_plan)
        object.__setattr__(self, "tracks", tracks)
        object.__setattr__(self, "services", services)
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "initial_plan", initial_plan)

        if not tracks or not all(isinstance(t, TrackSpec) for t in tracks):
            raise ValueError("scenario must define at least one TrackSpec")
        if not services or not all(isinstance(s, RolloutService) for s in services):
            raise ValueError("scenario must define at least one RolloutService")
        if not all(isinstance(dep, DependencyEdge) for dep in dependencies):
            raise ValueError("all dependencies must be DependencyEdge instances")

        track_ids = [t.track_id for t in tracks]
        if len(set(track_ids)) != len(track_ids):
            raise ValueError("duplicate track_id in scenario")
        track_set = set(track_ids)

        svc_ids = [s.service_id for s in services]
        if len(set(svc_ids)) != len(svc_ids):
            raise ValueError("duplicate service_id in scenario")
        svc_set = set(svc_ids)

        for svc in services:
            if svc.duration > self.horizon:
                raise ValueError(f"service {svc.service_id} duration exceeds horizon")
            if svc.target_window >= self.horizon:
                raise ValueError(f"service {svc.service_id} target_window must be < horizon")
            unknown_tracks = set(svc.allowed_tracks) - track_set
            if unknown_tracks:
                raise ValueError(f"service {svc.service_id} references unknown track(s): {sorted(unknown_tracks)}")

        seen_edges: set[tuple[str, str]] = set()
        indegree: dict[str, int] = {sid: 0 for sid in svc_ids}
        adj: dict[str, list[str]] = {sid: [] for sid in svc_ids}
        for edge in dependencies:
            if edge.upstream not in svc_set or edge.downstream not in svc_set:
                raise ValueError(f"dependency references unknown service: {edge.upstream}->{edge.downstream}")
            pair = (edge.upstream, edge.downstream)
            if pair in seen_edges:
                raise ValueError(f"duplicate dependency edge: {edge.upstream}->{edge.downstream}")
            seen_edges.add(pair)
            adj[edge.upstream].append(edge.downstream)
            indegree[edge.downstream] += 1

        # Verify acyclicity via Kahn's algorithm.
        queue = deque(sid for sid in svc_ids if indegree[sid] == 0)
        visited = 0
        while queue:
            cur = queue.popleft()
            visited += 1
            for nxt in adj[cur]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if visited != len(svc_ids):
            raise ValueError("service dependency graph contains a cycle")


def default_scenario() -> RolloutScenario:
    """Return a deterministic 7-service, 16-window canary rollout scenario."""
    tracks = (
        TrackSpec("canary", risk_multiplier=0.70, overhead_penalty=2.5, max_concurrent=2),
        TrackSpec("blue_green", risk_multiplier=0.85, overhead_penalty=1.2, max_concurrent=2),
        TrackSpec("rolling", risk_multiplier=1.00, overhead_penalty=0.0, max_concurrent=2),
    )
    services = (
        RolloutService("auth-db", "core", 2, 0, 3, 4.5, ("canary", "blue_green"), frozenset({6, 7})),
        RolloutService("token-svc", "core", 2, 3, 3, 3.5, ("canary", "blue_green", "rolling"), frozenset({8, 9})),
        RolloutService("billing-ledger", "payments", 3, 2, 4, 4.8, ("canary", "blue_green"), frozenset({10, 11})),
        RolloutService("checkout-api", "payments", 2, 6, 4, 3.8, ("canary", "blue_green", "rolling"), frozenset({12})),
        RolloutService("catalog-index", "search", 2, 1, 2, 2.6, ("blue_green", "rolling"), frozenset({5})),
        RolloutService("edge-gateway", "edge", 2, 8, 3, 4.0, ("canary", "blue_green"), frozenset({13, 14})),
        RolloutService("webhook-relay", "edge", 2, 4, 2, 2.2, ("canary", "blue_green", "rolling"), frozenset({9})),
    )
    dependencies = (
        DependencyEdge("auth-db", "token-svc", bake_windows=1),
        DependencyEdge("token-svc", "checkout-api", bake_windows=0),
        DependencyEdge("billing-ledger", "checkout-api", bake_windows=1),
        DependencyEdge("token-svc", "edge-gateway", bake_windows=1),
        DependencyEdge("catalog-index", "edge-gateway", bake_windows=0),
    )
    initial_plan = (
        RolloutSlot("auth-db", "canary", 0, 2),
        RolloutSlot("token-svc", "canary", 4, 2),
        RolloutSlot("billing-ledger", "canary", 3, 3),
        RolloutSlot("checkout-api", "canary", 8, 2),
        RolloutSlot("catalog-index", "blue_green", 6, 2),
        RolloutSlot("edge-gateway", "canary", 10, 2),
        RolloutSlot("webhook-relay", "canary", 12, 2),
    )
    return RolloutScenario(
        horizon=16,
        max_concurrent_risk=7.5,
        tracks=tracks,
        services=services,
        dependencies=dependencies,
        initial_plan=initial_plan,
    )


def evaluate_rollout_details(
    plan: Sequence[RolloutSlot], scenario: RolloutScenario
) -> dict[str, Any] | None:
    """Validate a rollout plan and return detailed metrics, or ``None`` if infeasible."""
    if not isinstance(plan, (tuple, list)) or len(plan) != len(scenario.services):
        return None

    svc_by_id = {s.service_id: s for s in scenario.services}
    track_by_id = {t.track_id: t for t in scenario.tracks}

    slot_by_id: dict[str, RolloutSlot] = {}
    window_risk = [0.0] * scenario.horizon
    window_squads: list[set[str]] = [set() for _ in range(scenario.horizon)]
    window_tracks: list[dict[str, int]] = [{} for _ in range(scenario.horizon)]

    drift_penalty = 0.0
    overhead_penalty = 0.0
    makespan = 0

    for entry in plan:
        if not isinstance(entry, RolloutSlot):
            return None
        if not isinstance(entry.service_id, str) or not isinstance(entry.track, str):
            return None
        if entry.service_id not in svc_by_id or entry.service_id in slot_by_id:
            return None
        if type(entry.start) is not int or type(entry.duration) is not int:
            return None

        svc = svc_by_id[entry.service_id]
        if entry.duration != svc.duration:
            return None
        if entry.start < 0 or entry.start + entry.duration > scenario.horizon:
            return None
        if entry.track not in svc.allowed_tracks or entry.track not in track_by_id:
            return None

        track = track_by_id[entry.track]
        effective_risk = svc.base_risk * track.risk_multiplier
        for w in range(entry.start, entry.start + entry.duration):
            if w in svc.blackout_windows:
                return None
            if svc.squad in window_squads[w]:
                return None
            window_squads[w].add(svc.squad)

            t_count = window_tracks[w].get(track.track_id, 0) + 1
            if t_count > track.max_concurrent:
                return None
            window_tracks[w][track.track_id] = t_count

            window_risk[w] += effective_risk
            if window_risk[w] > scenario.max_concurrent_risk + 1e-9:
                return None

        slot_by_id[entry.service_id] = entry
        drift_penalty += svc.priority * abs(entry.start - svc.target_window)
        overhead_penalty += track.overhead_penalty
        makespan = max(makespan, entry.start + entry.duration)

    if len(slot_by_id) != len(svc_by_id):
        return None

    for edge in scenario.dependencies:
        up = slot_by_id[edge.upstream]
        down = slot_by_id[edge.downstream]
        if up.start + up.duration + edge.bake_windows > down.start:
            return None

    peak_risk = max(window_risk) if window_risk else 0.0
    score = (
        SCORE_BASE
        - MAKESPAN_WEIGHT * makespan
        - DRIFT_WEIGHT * drift_penalty
        - OVERHEAD_WEIGHT * overhead_penalty
        - PEAK_RISK_WEIGHT * peak_risk
    )
    return {
        "score": round(score, 6),
        "makespan_windows": makespan,
        "target_drift_penalty": round(drift_penalty, 6),
        "track_overhead_penalty": round(overhead_penalty, 6),
        "peak_concurrent_risk": round(peak_risk, 6),
        "risk_headroom": round(max(0.0, scenario.max_concurrent_risk - peak_risk), 6),
    }


def validate_rollout(plan: RolloutPlan, scenario: RolloutScenario) -> float | None:
    """Return a finite rollout score for feasible plans, or ``None`` if infeasible."""
    details = evaluate_rollout_details(plan, scenario)
    return None if details is None else float(details["score"])


def propose_rollout(
    plan: RolloutPlan, rng: Random, scenario: RolloutScenario
) -> RolloutPlan:
    """Propose one neighborhood rollout edit: shift, track change, swap, or tighten."""
    if not isinstance(plan, (tuple, list)) or not plan:
        raise ValueError("cannot propose edit on empty or non-sequence rollout plan")
    entries = list(plan)
    if not all(isinstance(slot, RolloutSlot) for slot in entries):
        raise ValueError("all plan entries must be RolloutSlot instances")
    if not all(
        isinstance(slot.service_id, str)
        and isinstance(slot.track, str)
        and type(slot.start) is int
        and type(slot.duration) is int
        for slot in entries
    ):
        raise ValueError("RolloutSlot fields must have string ids/tracks and integer start/duration")

    svc_by_id = {s.service_id: s for s in scenario.services}
    idx_by_id = {slot.service_id: idx for idx, slot in enumerate(entries)}
    if len(entries) != len(svc_by_id) or set(idx_by_id) != set(svc_by_id):
        raise ValueError("plan services do not match scenario services")

    actions = ["shift", "track", "swap"]
    if scenario.dependencies:
        actions.append("tighten")
    action = rng.choice(actions)

    if action == "shift":
        i = rng.randrange(len(entries))
        delta = rng.choice((-2, -1, 1, 2))
        entries[i] = entries[i]._replace(start=entries[i].start + delta)
    elif action == "track":
        multi_track = [i for i, slot in enumerate(entries) if len(svc_by_id[slot.service_id].allowed_tracks) > 1]
        if multi_track:
            i = rng.choice(multi_track)
            slot = entries[i]
            options = [t for t in svc_by_id[slot.service_id].allowed_tracks if t != slot.track]
            entries[i] = slot._replace(track=rng.choice(options))
        else:
            i = rng.randrange(len(entries))
            entries[i] = entries[i]._replace(start=entries[i].start + rng.choice((-1, 1)))
    elif action == "swap":
        i = rng.randrange(len(entries))
        a = entries[i]
        others = [j for j, b in enumerate(entries) if b.start != a.start]
        if others:
            j = rng.choice(others)
            b = entries[j]
            entries[i] = a._replace(start=b.start)
            entries[j] = b._replace(start=a.start)
        else:
            entries[i] = a._replace(start=a.start + rng.choice((-1, 1)))
    else:
        edge = rng.choice(scenario.dependencies)
        up = entries[idx_by_id[edge.upstream]]
        down_idx = idx_by_id[edge.downstream]
        down = entries[down_idx]
        earliest = up.start + up.duration + edge.bake_windows
        if down.start != earliest:
            entries[down_idx] = down._replace(start=earliest)
        else:
            target = svc_by_id[down.service_id].target_window
            step = -1 if target < down.start else 1
            entries[down_idx] = down._replace(start=down.start + step)

    return tuple(entries)


def run_use_case(
    budget: int = 64,
    seed: int = 13,
    scenario: RolloutScenario | None = None,
) -> dict[str, Any]:
    """Run ExTS and fixed-width UCT on the canary release wave scheduling problem."""
    budget = require_nonneg_int(budget, "budget")
    seed = require_int(seed, "seed")
    active_scenario = default_scenario() if scenario is None else scenario
    if not isinstance(active_scenario, RolloutScenario):
        raise ValueError("scenario must be a RolloutScenario instance")

    initial_details = evaluate_rollout_details(active_scenario.initial_plan, active_scenario)
    if initial_details is None:
        raise ValueError("scenario initial_plan is infeasible")

    def _propose(plan: RolloutPlan, rng: Random) -> RolloutPlan:
        return propose_rollout(plan, rng, active_scenario)

    def _score(plan: RolloutPlan) -> float | None:
        return validate_rollout(plan, active_scenario)

    exts_res = run_search(
        budget=budget,
        seed=seed,
        baseline=False,
        initial=active_scenario.initial_plan,
        propose=_propose,
        score=_score,
        trace=True,
    )
    uct_res = run_search(
        budget=budget,
        seed=seed,
        baseline=True,
        initial=active_scenario.initial_plan,
        propose=_propose,
        score=_score,
        trace=True,
    )

    exts_summary = summarize_search_result(exts_res)
    uct_summary = summarize_search_result(uct_res)
    exts_details = evaluate_rollout_details(exts_res.best.plan, active_scenario)
    uct_details = evaluate_rollout_details(uct_res.best.plan, active_scenario)
    assert exts_details is not None and uct_details is not None

    exts_scale = Scale.fit([node.score for node in exts_res.nodes])
    exts_best_cap = capacity(exts_res.best, exts_scale)

    metrics = {
        "budget": budget,
        "seed": seed,
        "initial_score": initial_details["score"],
        "exts_best_score": exts_details["score"],
        "uct_best_score": uct_details["score"],
        "exts_gain": round(exts_details["score"] - initial_details["score"], 6),
        "uct_gain": round(uct_details["score"] - initial_details["score"], 6),
        "score_delta_exts_minus_uct": round(exts_details["score"] - uct_details["score"], 6),
        "exts_validation_calls": exts_summary["validation_calls"],
        "uct_validation_calls": uct_summary["validation_calls"],
        "exts_invalid_fraction": exts_summary["invalid_fraction"],
        "uct_invalid_fraction": uct_summary["invalid_fraction"],
        "exts_max_depth": exts_summary["max_depth"],
        "uct_max_depth": uct_summary["max_depth"],
        "exts_best_capacity": exts_best_cap,
        "exts_makespan_windows": exts_details["makespan_windows"],
        "uct_makespan_windows": uct_details["makespan_windows"],
        "exts_peak_concurrent_risk": exts_details["peak_concurrent_risk"],
        "uct_peak_concurrent_risk": uct_details["peak_concurrent_risk"],
    }

    result = {
        "initial": {
            "details": initial_details,
            "plan": [slot._asdict() for slot in active_scenario.initial_plan],
        },
        "exts": {
            "search": exts_summary,
            "details": exts_details,
            "best_plan": [slot._asdict() for slot in exts_res.best.plan],
        },
        "uct": {
            "search": uct_summary,
            "details": uct_details,
            "best_plan": [slot._asdict() for slot in uct_res.best.plan],
        },
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }
