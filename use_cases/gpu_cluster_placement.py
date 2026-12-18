"""Multi-tenant GPU inference placement using budgeted branch search.

Models placing latency-sensitive ML inference microservices across a
heterogeneous multi-zone GPU cluster with VRAM limits, compute caps, NVLink
requirements, high-availability anti-affinity rules, and weighted pipeline
network hops. Compares ExTS against fixed-width UCT under equal validation
budgets.
"""
from __future__ import annotations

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

SLUG = "gpu_cluster_placement"
TITLE = "Multi-Tenant GPU Inference Placement"
SUMMARY = (
    "Optimize multi-service ML inference placement across heterogeneous GPU nodes "
    "under VRAM, compute, NVLink, and anti-affinity constraints using ExTS vs UCT."
)

SAME_NODE_RTT_MS = 0.0
SAME_ZONE_RTT_MS = 1.5
CROSS_ZONE_RTT_MS = 6.0
COST_WEIGHT = 1.2
HEADROOM_PENALTY_WEIGHT = 40.0
SCORE_BASE = 200.0


class ServicePlacement(NamedTuple):
    """Immutable placement of one inference service onto a cluster GPU node."""

    service_id: str
    node_id: str


PlacementPlan = tuple[ServicePlacement, ...]


@dataclass(frozen=True, slots=True)
class ClusterNode:
    """Heterogeneous GPU host capacity, locality, cost, and interconnect flags."""

    node_id: str
    zone: str
    vram_gb: int
    compute_units: int
    hourly_cost: float
    nvlink: bool

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("node_id must be a non-empty string")
        if not isinstance(self.zone, str) or not self.zone.strip():
            raise ValueError("zone must be a non-empty string")
        require_pos_int(self.vram_gb, "vram_gb")
        require_pos_int(self.compute_units, "compute_units")
        require_pos_float(self.hourly_cost, "hourly_cost")
        if not isinstance(self.nvlink, bool):
            raise ValueError("nvlink must be a bool")


@dataclass(frozen=True, slots=True)
class InferenceService:
    """Resource footprint, interconnect requirement, and anti-affinity group."""

    service_id: str
    vram_gb: int
    compute_units: int
    requires_nvlink: bool = False
    anti_affinity_group: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.service_id, str) or not self.service_id.strip():
            raise ValueError("service_id must be a non-empty string")
        require_pos_int(self.vram_gb, "vram_gb")
        require_pos_int(self.compute_units, "compute_units")
        if not isinstance(self.requires_nvlink, bool):
            raise ValueError("requires_nvlink must be a bool")
        if self.anti_affinity_group is not None and (
            not isinstance(self.anti_affinity_group, str)
            or not self.anti_affinity_group.strip()
        ):
            raise ValueError("anti_affinity_group must be None or a non-empty string")


@dataclass(frozen=True, slots=True)
class PipelineLink:
    """Weighted RPC/tensor-transfer edge between two inference microservices."""

    src: str
    dst: str
    qps_weight: float

    def __post_init__(self) -> None:
        if not isinstance(self.src, str) or not self.src.strip():
            raise ValueError("src must be a non-empty string")
        if not isinstance(self.dst, str) or not self.dst.strip():
            raise ValueError("dst must be a non-empty string")
        if self.src == self.dst:
            raise ValueError("pipeline link cannot be a self-loop")
        require_pos_float(self.qps_weight, "qps_weight")


@dataclass(frozen=True, slots=True)
class ClusterScenario:
    """Immutable specification of a multi-tenant GPU placement scenario."""

    nodes: tuple[ClusterNode, ...]
    services: tuple[InferenceService, ...]
    links: tuple[PipelineLink, ...]
    initial_plan: PlacementPlan
    headroom_target: float = 0.85

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        services = tuple(self.services)
        links = tuple(self.links)
        initial_plan = tuple(self.initial_plan)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "services", services)
        object.__setattr__(self, "links", links)
        object.__setattr__(self, "initial_plan", initial_plan)

        if not nodes or not all(isinstance(n, ClusterNode) for n in nodes):
            raise ValueError("scenario must define at least one ClusterNode")
        if not services or not all(isinstance(s, InferenceService) for s in services):
            raise ValueError("scenario must define at least one InferenceService")
        if not all(isinstance(link, PipelineLink) for link in links):
            raise ValueError("all links must be PipelineLink instances")

        target = require_finite_float(self.headroom_target, "headroom_target")
        if not (0.0 < target <= 1.0):
            raise ValueError("headroom_target must be in (0, 1]")

        node_ids = [n.node_id for n in nodes]
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("duplicate node_id in scenario")

        svc_ids = [s.service_id for s in services]
        if len(set(svc_ids)) != len(svc_ids):
            raise ValueError("duplicate service_id in scenario")
        svc_set = set(svc_ids)

        seen_links: set[tuple[str, str]] = set()
        for link in links:
            if link.src not in svc_set or link.dst not in svc_set:
                raise ValueError(f"pipeline link references unknown service: {link.src}->{link.dst}")
            key = (link.src, link.dst)
            if key in seen_links:
                raise ValueError(f"duplicate pipeline link: {link.src}->{link.dst}")
            seen_links.add(key)


def default_scenario() -> ClusterScenario:
    """Return a deterministic 5-node, 8-service multi-zone GPU placement scenario."""
    nodes = (
        ClusterNode("gpu-a1", "us-east-1a", 80, 100, 6.4, True),
        ClusterNode("gpu-a2", "us-east-1a", 48, 70, 3.8, False),
        ClusterNode("gpu-b1", "us-east-1b", 80, 100, 6.4, True),
        ClusterNode("gpu-b2", "us-east-1b", 48, 70, 3.8, False),
        ClusterNode("gpu-c1", "us-east-1c", 64, 85, 5.0, True),
    )
    services = (
        InferenceService("router", 12, 20, False, None),
        InferenceService("llm-primary", 44, 55, True, "llm-ha"),
        InferenceService("llm-standby", 44, 55, True, "llm-ha"),
        InferenceService("embedder", 18, 25, False, "retrieval-ha"),
        InferenceService("reranker", 20, 30, True, "retrieval-ha"),
        InferenceService("vision-ocr", 28, 35, False, None),
        InferenceService("safety-guard", 16, 22, False, None),
        InferenceService("summarizer", 24, 30, False, None),
    )
    links = (
        PipelineLink("router", "embedder", 3.0),
        PipelineLink("embedder", "reranker", 2.5),
        PipelineLink("reranker", "llm-primary", 3.5),
        PipelineLink("llm-primary", "safety-guard", 3.0),
        PipelineLink("router", "vision-ocr", 1.5),
        PipelineLink("vision-ocr", "summarizer", 2.0),
        PipelineLink("llm-standby", "safety-guard", 1.0),
    )
    initial_plan = (
        ServicePlacement("router", "gpu-b2"),
        ServicePlacement("llm-primary", "gpu-a1"),
        ServicePlacement("llm-standby", "gpu-c1"),
        ServicePlacement("embedder", "gpu-c1"),
        ServicePlacement("reranker", "gpu-b1"),
        ServicePlacement("vision-ocr", "gpu-a2"),
        ServicePlacement("safety-guard", "gpu-b2"),
        ServicePlacement("summarizer", "gpu-b1"),
    )
    return ClusterScenario(nodes=nodes, services=services, links=links, initial_plan=initial_plan)


def evaluate_placement_details(
    plan: Sequence[ServicePlacement], scenario: ClusterScenario
) -> dict[str, Any] | None:
    """Validate a placement plan and compute its detailed objective breakdown.

    Returns ``None`` if any hard constraint (service coverage, node validity,
    NVLink requirement, VRAM/compute capacity, or HA anti-affinity) is violated.
    """
    if not isinstance(plan, (tuple, list)) or len(plan) != len(scenario.services):
        return None

    node_by_id = {n.node_id: n for n in scenario.nodes}
    svc_by_id = {s.service_id: s for s in scenario.services}

    assigned: dict[str, str] = {}
    vram_used: dict[str, int] = {n.node_id: 0 for n in scenario.nodes}
    cu_used: dict[str, int] = {n.node_id: 0 for n in scenario.nodes}
    aa_groups: dict[str, set[str]] = {n.node_id: set() for n in scenario.nodes}

    for entry in plan:
        if not isinstance(entry, ServicePlacement):
            return None
        if not isinstance(entry.service_id, str) or not isinstance(entry.node_id, str):
            return None
        if entry.service_id not in svc_by_id or entry.service_id in assigned:
            return None
        if entry.node_id not in node_by_id:
            return None

        svc = svc_by_id[entry.service_id]
        node = node_by_id[entry.node_id]

        if svc.requires_nvlink and not node.nvlink:
            return None
        if svc.anti_affinity_group is not None:
            if svc.anti_affinity_group in aa_groups[node.node_id]:
                return None
            aa_groups[node.node_id].add(svc.anti_affinity_group)

        vram_used[node.node_id] += svc.vram_gb
        cu_used[node.node_id] += svc.compute_units
        if vram_used[node.node_id] > node.vram_gb or cu_used[node.node_id] > node.compute_units:
            return None
        assigned[entry.service_id] = entry.node_id

    if len(assigned) != len(svc_by_id):
        return None

    network_penalty = 0.0
    cross_zone_links = 0
    colocated_links = 0
    for link in scenario.links:
        n_src = node_by_id[assigned[link.src]]
        n_dst = node_by_id[assigned[link.dst]]
        if n_src.node_id == n_dst.node_id:
            hop_rtt = SAME_NODE_RTT_MS
            colocated_links += 1
        elif n_src.zone == n_dst.zone:
            hop_rtt = SAME_ZONE_RTT_MS
        else:
            hop_rtt = CROSS_ZONE_RTT_MS
            cross_zone_links += 1
        network_penalty += hop_rtt * link.qps_weight

    active_nodes = [n for n in scenario.nodes if vram_used[n.node_id] > 0]
    active_hourly_cost = sum(n.hourly_cost for n in active_nodes)
    headroom_penalty = 0.0
    max_vram_util = 0.0
    for n in active_nodes:
        util = vram_used[n.node_id] / n.vram_gb
        if util > max_vram_util:
            max_vram_util = util
        if util > scenario.headroom_target:
            headroom_penalty += HEADROOM_PENALTY_WEIGHT * (util - scenario.headroom_target)

    score = SCORE_BASE - network_penalty - COST_WEIGHT * active_hourly_cost - headroom_penalty
    return {
        "score": round(score, 6),
        "network_penalty": round(network_penalty, 6),
        "active_hourly_cost": round(active_hourly_cost, 6),
        "active_nodes": len(active_nodes),
        "max_vram_utilization": round(max_vram_util, 6),
        "headroom_penalty": round(headroom_penalty, 6),
        "cross_zone_links": cross_zone_links,
        "colocated_links": colocated_links,
    }


def validate_placement(plan: PlacementPlan, scenario: ClusterScenario) -> float | None:
    """Return a finite placement score for feasible plans, or ``None`` if infeasible."""
    details = evaluate_placement_details(plan, scenario)
    return None if details is None else float(details["score"])


def propose_placement(
    plan: PlacementPlan, rng: Random, scenario: ClusterScenario
) -> PlacementPlan:
    """Propose one neighborhood edit: migrate, swap, or pipeline co-locate."""
    if not isinstance(plan, (tuple, list)) or not plan:
        raise ValueError("cannot propose edit on empty or non-sequence placement plan")
    entries = list(plan)
    if not all(isinstance(p, ServicePlacement) for p in entries):
        raise ValueError("all plan entries must be ServicePlacement instances")
    if not all(isinstance(p.service_id, str) and isinstance(p.node_id, str) for p in entries):
        raise ValueError("ServicePlacement fields service_id and node_id must be strings")

    node_ids = tuple(n.node_id for n in scenario.nodes)
    expected_services = {s.service_id for s in scenario.services}
    index_by_service = {p.service_id: idx for idx, p in enumerate(entries)}
    if len(entries) != len(expected_services) or set(index_by_service) != expected_services:
        raise ValueError("plan services do not match scenario services")

    actions = ["migrate", "swap"]
    if scenario.links:
        actions.append("colocate")
    action = rng.choice(actions)

    if action == "migrate":
        i = rng.randrange(len(entries))
        current = entries[i]
        alternatives = [nid for nid in node_ids if nid != current.node_id]
        if alternatives:
            entries[i] = current._replace(node_id=rng.choice(alternatives))
    elif action == "swap":
        i = rng.randrange(len(entries))
        current = entries[i]
        others = [j for j, other in enumerate(entries) if other.node_id != current.node_id]
        if others:
            j = rng.choice(others)
            other = entries[j]
            entries[i] = current._replace(node_id=other.node_id)
            entries[j] = other._replace(node_id=current.node_id)
        else:
            alternatives = [nid for nid in node_ids if nid != current.node_id]
            if alternatives:
                entries[i] = current._replace(node_id=rng.choice(alternatives))
    else:
        separated = [
            link
            for link in scenario.links
            if entries[index_by_service[link.src]].node_id
            != entries[index_by_service[link.dst]].node_id
        ]
        if separated:
            link = rng.choice(separated)
            src_idx = index_by_service[link.src]
            dst_idx = index_by_service[link.dst]
            if rng.choice((True, False)):
                entries[src_idx] = entries[src_idx]._replace(node_id=entries[dst_idx].node_id)
            else:
                entries[dst_idx] = entries[dst_idx]._replace(node_id=entries[src_idx].node_id)
        else:
            i = rng.randrange(len(entries))
            current = entries[i]
            alternatives = [nid for nid in node_ids if nid != current.node_id]
            if alternatives:
                entries[i] = current._replace(node_id=rng.choice(alternatives))

    return tuple(entries)


def run_use_case(
    budget: int = 64,
    seed: int = 11,
    scenario: ClusterScenario | None = None,
) -> dict[str, Any]:
    """Run ExTS and fixed-width UCT on the GPU cluster placement problem."""
    budget = require_nonneg_int(budget, "budget")
    seed = require_int(seed, "seed")
    active_scenario = default_scenario() if scenario is None else scenario
    if not isinstance(active_scenario, ClusterScenario):
        raise ValueError("scenario must be a ClusterScenario instance")

    initial_details = evaluate_placement_details(active_scenario.initial_plan, active_scenario)
    if initial_details is None:
        raise ValueError("scenario initial_plan is infeasible")

    def _propose(plan: PlacementPlan, rng: Random) -> PlacementPlan:
        return propose_placement(plan, rng, active_scenario)

    def _score(plan: PlacementPlan) -> float | None:
        return validate_placement(plan, active_scenario)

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
    exts_details = evaluate_placement_details(exts_res.best.plan, active_scenario)
    uct_details = evaluate_placement_details(uct_res.best.plan, active_scenario)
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
        "exts_active_hourly_cost": exts_details["active_hourly_cost"],
        "uct_active_hourly_cost": uct_details["active_hourly_cost"],
        "exts_network_penalty": exts_details["network_penalty"],
        "uct_network_penalty": uct_details["network_penalty"],
        "exts_active_nodes": exts_details["active_nodes"],
        "uct_active_nodes": uct_details["active_nodes"],
    }

    result = {
        "initial": {
            "details": initial_details,
            "plan": [p._asdict() for p in active_scenario.initial_plan],
        },
        "exts": {
            "search": exts_summary,
            "details": exts_details,
            "best_plan": [p._asdict() for p in exts_res.best.plan],
        },
        "uct": {
            "search": uct_summary,
            "details": uct_details,
            "best_plan": [p._asdict() for p in uct_res.best.plan],
        },
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }
