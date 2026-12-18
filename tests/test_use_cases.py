"""Comprehensive unit, oracle, mutation-killing, and CLI tests for practical use cases."""
from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
import tracemalloc
import unittest
from pathlib import Path

from benchmarks import bench_use_cases
from use_cases import (
    USE_CASE_MODULES,
    gpu_cluster_placement as gpu_uc,
    rag_pipeline_tuner as rag_uc,
    release_rollout_planner as rollout_uc,
    run_all_use_cases,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _independent_gpu_oracle(
    plan: tuple[gpu_uc.ServicePlacement, ...],
    scenario: gpu_uc.ClusterScenario,
) -> float | None:
    """Independent from-scratch verifier for GPU cluster placement constraints & score."""
    if len(plan) != len(scenario.services):
        return None
    nodes = {n.node_id: n for n in scenario.nodes}
    svcs = {s.service_id: s for s in scenario.services}
    placement: dict[str, str] = {}
    for item in plan:
        if not isinstance(item, gpu_uc.ServicePlacement):
            return None
        if item.service_id not in svcs or item.service_id in placement or item.node_id not in nodes:
            return None
        placement[item.service_id] = item.node_id

    for n in scenario.nodes:
        hosted = [svcs[sid] for sid, nid in placement.items() if nid == n.node_id]
        if sum(s.vram_gb for s in hosted) > n.vram_gb:
            return None
        if sum(s.compute_units for s in hosted) > n.compute_units:
            return None
        if any(s.requires_nvlink and not n.nvlink for s in hosted):
            return None
        groups = [s.anti_affinity_group for s in hosted if s.anti_affinity_group is not None]
        if len(groups) != len(set(groups)):
            return None

    rtt = 0.0
    for link in scenario.links:
        ns, nd = nodes[placement[link.src]], nodes[placement[link.dst]]
        hop = 0.0 if ns.node_id == nd.node_id else (1.5 if ns.zone == nd.zone else 6.0)
        rtt += hop * link.qps_weight

    active = [n for n in scenario.nodes if any(nid == n.node_id for nid in placement.values())]
    cost = sum(n.hourly_cost for n in active)
    headroom = 0.0
    for n in active:
        used = sum(svcs[sid].vram_gb for sid, nid in placement.items() if nid == n.node_id)
        util = used / n.vram_gb
        if util > scenario.headroom_target:
            headroom += 40.0 * (util - scenario.headroom_target)
    return round(200.0 - rtt - 1.2 * cost - headroom, 6)


def _independent_rollout_oracle(
    plan: tuple[rollout_uc.RolloutSlot, ...],
    scenario: rollout_uc.RolloutScenario,
) -> float | None:
    """Independent from-scratch verifier for canary rollout constraints & score."""
    if len(plan) != len(scenario.services):
        return None
    svcs = {s.service_id: s for s in scenario.services}
    tracks = {t.track_id: t for t in scenario.tracks}
    by_id: dict[str, rollout_uc.RolloutSlot] = {}
    for slot in plan:
        if not isinstance(slot, rollout_uc.RolloutSlot):
            return None
        if slot.service_id not in svcs or slot.service_id in by_id:
            return None
        if type(slot.start) is not int or type(slot.duration) is not int:
            return None
        svc = svcs[slot.service_id]
        if slot.duration != svc.duration or slot.start < 0 or slot.start + slot.duration > scenario.horizon:
            return None
        if slot.track not in svc.allowed_tracks or slot.track not in tracks:
            return None
        if any(w in svc.blackout_windows for w in range(slot.start, slot.start + slot.duration)):
            return None
        by_id[slot.service_id] = slot

    for edge in scenario.dependencies:
        up, down = by_id[edge.upstream], by_id[edge.downstream]
        if up.start + up.duration + edge.bake_windows > down.start:
            return None

    peak_risk = 0.0
    for w in range(scenario.horizon):
        active = [s for s in plan if s.start <= w < s.start + s.duration]
        squads = [svcs[s.service_id].squad for s in active]
        if len(squads) != len(set(squads)):
            return None
        for t in scenario.tracks:
            if sum(1 for s in active if s.track == t.track_id) > t.max_concurrent:
                return None
        risk = sum(svcs[s.service_id].base_risk * tracks[s.track].risk_multiplier for s in active)
        if risk > scenario.max_concurrent_risk + 1e-9:
            return None
        peak_risk = max(peak_risk, risk)

    makespan = max(s.start + s.duration for s in plan)
    drift = sum(svcs[s.service_id].priority * abs(s.start - svcs[s.service_id].target_window) for s in plan)
    overhead = sum(tracks[s.track].overhead_penalty for s in plan)
    return round(200.0 - 2.5 * makespan - 1.5 * drift - 2.0 * overhead - 2.0 * peak_risk, 6)


def _independent_rag_oracle(
    plan: tuple[rag_uc.StageSetting, ...],
    scenario: rag_uc.RetrievalScenario,
) -> dict[str, float] | None:
    """Independent from-scratch verifier for RAG structural, SLA, and IR score invariants."""
    if len(plan) != len(rag_uc.PARAM_ORDER):
        return None
    cfg: dict[str, int] = {}
    for item in plan:
        if not isinstance(item, rag_uc.StageSetting) or type(item.value) is not int:
            return None
        if item.param not in rag_uc.PARAM_LADDERS or item.param in cfg:
            return None
        if item.value not in rag_uc.PARAM_LADDERS[item.param]:
            return None
        cfg[item.param] = item.value

    if cfg["rerank_top_k"] > cfg["bm25_k"] + cfg["dense_k"]:
        return None
    if cfg["context_chunks"] > cfg["rerank_top_k"]:
        return None
    stride = cfg["chunk_tokens"] * (1.0 - cfg["overlap_pct"] / 100.0)
    if stride < 96.0:
        return None

    scale = 256.0 / stride
    mem = 85.0 + 180.0 * scale + 1.8 * cfg["dense_k"]
    tokens = cfg["context_chunks"] * cfg["chunk_tokens"]
    lat = (
        12.0
        + 1.1 * cfg["bm25_k"]
        + 2.3 * cfg["dense_k"]
        + 4.8 * cfg["rerank_top_k"]
        + 0.018 * tokens
        + 6.0 * max(0.0, scale - 1.0)
    )
    if mem > scenario.slas.max_index_memory_mb + 1e-9:
        return None
    if tokens > scenario.slas.max_context_tokens:
        return None
    if lat > scenario.slas.max_p95_latency_ms + 1e-9:
        return None

    # Independent IR scoring (NDCG, graded recall, and SLA-penalized objective).
    n_docs = len(scenario.documents)
    df: dict[str, int] = {}
    doc_terms: dict[str, set[str]] = {}
    fit: dict[str, float] = {}
    for doc in scenario.documents:
        tset = set(doc.terms)
        doc_terms[doc.doc_id] = tset
        for t in tset:
            df[t] = df.get(t, 0) + 1
        size_fit = max(0.55, 1.0 - 0.18 * abs(math.log2(cfg["chunk_tokens"] / doc.optimal_chunk_tokens)))
        if doc.boundary_sensitive:
            bnd_fit = 0.80 + 0.20 * min(1.0, cfg["overlap_pct"] / 20.0)
        else:
            bnd_fit = 1.0 - 0.02 * max(0.0, (cfg["overlap_pct"] - 20.0) / 20.0)
        fit[doc.doc_id] = size_fit * bnd_fit

    alpha = cfg["fusion_pct"] / 100.0
    ndcg_sum = 0.0
    recall_sum = 0.0
    for q in scenario.queries:
        qset = set(q.terms)
        q_denom = math.fsum(math.log(1.0 + n_docs / (1.0 + df.get(t, 0))) for t in sorted(qset)) or 1.0
        lex: dict[str, float] = {}
        dense: dict[str, float] = {}
        qn = math.sqrt(sum(x * x for x in q.embedding))
        for doc in scenario.documents:
            ov = sorted(qset & doc_terms[doc.doc_id])
            raw_lex = math.fsum(math.log(1.0 + n_docs / (1.0 + df[t])) for t in ov) / q_denom
            dn = math.sqrt(sum(x * x for x in doc.embedding))
            cos = max(0.0, sum(a * b for a, b in zip(q.embedding, doc.embedding)) / (qn * dn))
            lex[doc.doc_id] = raw_lex * fit[doc.doc_id]
            dense[doc.doc_id] = cos * (0.75 + 0.25 * fit[doc.doc_id])

        b_top = sorted((d.doc_id for d in scenario.documents), key=lambda x: (-lex[x], x))[: cfg["bm25_k"]]
        d_top = sorted((d.doc_id for d in scenario.documents), key=lambda x: (-dense[x], x))[: cfg["dense_k"]]
        cands = sorted(set(b_top) | set(d_top))
        ml = max((lex[c] for c in cands), default=0.0)
        md = max((dense[c] for c in cands), default=0.0)
        fused = sorted(
            cands,
            key=lambda c: (-(alpha * (lex[c] / ml if ml > 0 else 0.0) + (1.0 - alpha) * (dense[c] / md if md > 0 else 0.0)), c),
        )[: cfg["rerank_top_k"]]
        reranked = sorted(
            fused,
            key=lambda c: (-(0.48 * lex[c] + 0.42 * dense[c] + 0.10 * fit[c]), c),
        )[: cfg["context_chunks"]]

        rel_map = dict(q.relevant_docs)
        dcg = sum(rel_map.get(c, 0.0) / math.log2(r + 2.0) for r, c in enumerate(reranked))
        ideal = sorted((g for _, g in q.relevant_docs), reverse=True)[: cfg["context_chunks"]]
        idcg = sum(g / math.log2(r + 2.0) for r, g in enumerate(ideal))
        ndcg_sum += dcg / idcg if idcg > 0 else 0.0
        rel_total = sum(g for _, g in q.relevant_docs)
        captured = sum(rel_map.get(c, 0.0) * fit[c] for c in reranked if c in rel_map)
        recall_sum += min(1.0, captured / rel_total) if rel_total > 0 else 0.0

    mean_ndcg = ndcg_sum / len(scenario.queries)
    mean_recall = recall_sum / len(scenario.queries)
    score = (
        100.0 * (0.65 * mean_ndcg + 0.35 * mean_recall)
        - 6.0 * (lat / scenario.slas.max_p95_latency_ms)
        - 4.0 * (tokens / scenario.slas.max_context_tokens)
    )
    return {
        "score": round(score, 6),
        "mean_ndcg": round(mean_ndcg, 6),
        "mean_recall": round(mean_recall, 6),
        "effective_stride": round(stride, 6),
        "index_memory_mb": round(mem, 6),
        "context_tokens": tokens,
        "p95_latency_ms": round(lat, 6),
    }


class TestGpuClusterPlacement(unittest.TestCase):
    def test_exact_initial_score_and_objective_deltas(self):
        sc = gpu_uc.default_scenario()
        details = gpu_uc.evaluate_placement_details(sc.initial_plan, sc)
        self.assertIsNotNone(details)
        assert details is not None
        # Manual computation for default initial plan:
        # Cross-zone links: router(1b)->embedder(1c) 3*6=18, embedder(1c)->reranker(1b) 2.5*6=15,
        # reranker(1b)->llm-primary(1a) 3.5*6=21, llm-primary(1a)->safety-guard(1b) 3*6=18,
        # router(1b)->vision-ocr(1a) 1.5*6=9, vision-ocr(1a)->summarizer(1b) 2*6=12,
        # llm-standby(1c)->safety-guard(1b) 1*6=6 -> total network_penalty = 99.0.
        # Active cost: all 5 nodes = 6.4+3.8+6.4+3.8+5.0 = 25.4 -> 1.2*25.4 = 30.48.
        # Headroom: gpu-c1 uses 44+18=62/64 = 0.96875 -> excess = 0.11875 -> 40*0.11875 = 4.75.
        # Score = 200 - 99.0 - 30.48 - 4.75 = 65.77.
        self.assertAlmostEqual(details["network_penalty"], 99.0, places=6)
        self.assertAlmostEqual(details["active_hourly_cost"], 25.4, places=6)
        self.assertAlmostEqual(details["headroom_penalty"], 4.75, places=6)
        self.assertAlmostEqual(details["score"], 65.77, places=6)
        self.assertEqual(details["score"], _independent_gpu_oracle(sc.initial_plan, sc))

        # Single-term delta 1: move vision-ocr from gpu-a2 (1a) to gpu-b2 (1b, 28+28=56>48 invalid);
        # instead move router from gpu-b2 (1b) to gpu-a2 (1a, 28+12=40/48, 35+20=55/70):
        # router->vision-ocr changes cross-zone(6) to same-node(0): -9.0 network penalty,
        # headroom on gpu-a2 = 40/48 = 0.8333 <= 0.85 (0 headroom penalty).
        moved_router = tuple(
            p._replace(node_id="gpu-a2") if p.service_id == "router" else p
            for p in sc.initial_plan
        )
        d2 = gpu_uc.evaluate_placement_details(moved_router, sc)
        self.assertIsNotNone(d2)
        assert d2 is not None
        self.assertAlmostEqual(d2["network_penalty"], 90.0, places=6)
        self.assertAlmostEqual(d2["score"] - details["score"], 9.0, places=6)

        # Single-term delta 2: consolidate vision-ocr onto gpu-b1 (44+28=72/80 = 0.90 > 0.85)
        # emptying gpu-a2 (-3.8 hourly cost -> +4.56 score), vision-ocr->summarizer becomes same-node (-12.0),
        # router->vision-ocr becomes same-zone (-6.75), headroom penalty on gpu-b1 = 40*(0.90-0.85)=2.0.
        consolidated = tuple(
            p._replace(node_id="gpu-b1") if p.service_id == "vision-ocr" else p
            for p in sc.initial_plan
        )
        d3 = gpu_uc.evaluate_placement_details(consolidated, sc)
        self.assertIsNotNone(d3)
        assert d3 is not None
        self.assertEqual(d3["active_nodes"], 4)
        self.assertAlmostEqual(d3["active_hourly_cost"], 21.6, places=6)
        self.assertAlmostEqual(d3["headroom_penalty"], 6.75, places=6)
        self.assertAlmostEqual(d3["score"], _independent_gpu_oracle(consolidated, sc), places=6)

    def test_isolated_negative_constraints_and_oracle_guards(self):
        # Construct a clean minimal scenario where each constraint can be broken in isolation.
        nodes = (
            gpu_uc.ClusterNode("n-nv", "z1", vram_gb=60, compute_units=60, hourly_cost=4.0, nvlink=True),
            gpu_uc.ClusterNode("n-plain", "z2", vram_gb=60, compute_units=60, hourly_cost=3.0, nvlink=False),
            gpu_uc.ClusterNode("n-tight-cu", "z1", vram_gb=100, compute_units=30, hourly_cost=3.5, nvlink=True),
            gpu_uc.ClusterNode("n-tight-vram", "z2", vram_gb=30, compute_units=100, hourly_cost=3.5, nvlink=True),
        )
        svcs = (
            gpu_uc.InferenceService("s1", vram_gb=25, compute_units=25, requires_nvlink=True, anti_affinity_group="ha"),
            gpu_uc.InferenceService("s2", vram_gb=25, compute_units=25, requires_nvlink=False, anti_affinity_group="ha"),
            gpu_uc.InferenceService("s3", vram_gb=20, compute_units=20, requires_nvlink=False, anti_affinity_group=None),
        )
        valid = (
            gpu_uc.ServicePlacement("s1", "n-nv"),
            gpu_uc.ServicePlacement("s2", "n-plain"),
            gpu_uc.ServicePlacement("s3", "n-plain"),
        )
        sc = gpu_uc.ClusterScenario(nodes=nodes, services=svcs, links=(), initial_plan=valid)
        self.assertIsNotNone(gpu_uc.validate_placement(valid, sc))
        self.assertIsNotNone(_independent_gpu_oracle(valid, sc))

        negatives = [
            # 1. Missing service
            valid[:-1],
            # 2. Duplicate service
            (valid[0], valid[0], valid[1]),
            # 3. Unknown service
            (gpu_uc.ServicePlacement("ghost", "n-nv"), valid[1], valid[2]),
            # 4. Unknown node
            (gpu_uc.ServicePlacement("s1", "n-missing"), valid[1], valid[2]),
            # 5. Non-ServicePlacement record
            (("s1", "n-nv"), valid[1], valid[2]),
            # 6. NVLink violation ONLY (VRAM=25<=60, CU=25<=60, anti-affinity distinct)
            (
                gpu_uc.ServicePlacement("s1", "n-plain"),
                gpu_uc.ServicePlacement("s2", "n-nv"),
                gpu_uc.ServicePlacement("s3", "n-nv"),
            ),
            # 7. Anti-affinity violation ONLY (s1+s2 on n-nv: VRAM=50<=60, CU=50<=60, nvlink=True)
            (
                gpu_uc.ServicePlacement("s1", "n-nv"),
                gpu_uc.ServicePlacement("s2", "n-nv"),
                gpu_uc.ServicePlacement("s3", "n-plain"),
            ),
            # 8. Compute overflow ONLY (s1+s3 on n-tight-cu: VRAM=45<=100, CU=45>30, nvlink=True, no AA conflict)
            (
                gpu_uc.ServicePlacement("s1", "n-tight-cu"),
                gpu_uc.ServicePlacement("s2", "n-plain"),
                gpu_uc.ServicePlacement("s3", "n-tight-cu"),
            ),
            # 9. VRAM overflow ONLY (s1+s3 on n-tight-vram: VRAM=45>30, CU=45<=100, nvlink=True, no AA conflict)
            (
                gpu_uc.ServicePlacement("s1", "n-tight-vram"),
                gpu_uc.ServicePlacement("s2", "n-plain"),
                gpu_uc.ServicePlacement("s3", "n-tight-vram"),
            ),
        ]
        for bad in negatives:
            self.assertIsNone(gpu_uc.validate_placement(bad, sc), f"expected invalid: {bad}")
            self.assertIsNone(_independent_gpu_oracle(bad, sc), f"oracle should reject: {bad}")

    def test_propose_operators_and_single_node_edge_case(self):
        sc = gpu_uc.default_scenario()
        rng = random.Random(42)
        snapshot = repr(sc.initial_plan)
        changed_counts = set()
        for _ in range(100):
            cand = gpu_uc.propose_placement(sc.initial_plan, rng, sc)
            diffs = [i for i, (a, b) in enumerate(zip(sc.initial_plan, cand)) if a != b]
            changed_counts.add(len(diffs))
            self.assertIn(len(diffs), (1, 2))
        self.assertEqual(changed_counts, {1, 2})
        self.assertEqual(repr(sc.initial_plan), snapshot)

        # Single-node, single-service degenerate scenario
        single = gpu_uc.ClusterScenario(
            nodes=(gpu_uc.ClusterNode("only", "z1", 32, 32, 2.0, True),),
            services=(gpu_uc.InferenceService("svc", 16, 16, True, None),),
            links=(),
            initial_plan=(gpu_uc.ServicePlacement("svc", "only"),),
        )
        out = gpu_uc.run_use_case(budget=8, seed=3, scenario=single)
        self.assertEqual(out["metrics"]["exts_best_score"], out["metrics"]["initial_score"])
        self.assertEqual(out["metrics"]["exts_validation_calls"], 9)

    def test_end_to_end_exts_vs_uct_and_deep_isolation(self):
        out1 = gpu_uc.run_use_case(budget=64, seed=11)
        m = out1["metrics"]
        self.assertEqual(m["exts_validation_calls"], 65)
        self.assertEqual(m["uct_validation_calls"], 65)
        self.assertGreater(m["exts_best_score"], m["initial_score"])
        self.assertGreater(m["uct_best_score"], m["initial_score"])
        self.assertGreater(m["exts_invalid_fraction"], 0.1)

        # Verify ExTS and UCT exercise their distinct policy rules
        exts_reasons = set(out1["result"]["exts"]["search"]["decision_counts"])
        uct_reasons = set(out1["result"]["uct"]["search"]["decision_counts"])
        self.assertTrue({"widen", "deepen"} & exts_reasons)
        self.assertTrue({"fill", "uct"} <= uct_reasons)
        self.assertNotIn("fill", exts_reasons)
        self.assertNotEqual(
            out1["result"]["exts"]["search"]["best_path"],
            out1["result"]["uct"]["search"]["best_path"],
        )

        # Independent oracle verification of both returned best plans
        sc = gpu_uc.default_scenario()
        for key in ("exts", "uct"):
            plan = tuple(gpu_uc.ServicePlacement(**p) for p in out1["result"][key]["best_plan"])
            oracle_score = _independent_gpu_oracle(plan, sc)
            self.assertEqual(oracle_score, out1["result"][key]["details"]["score"])

        # Zero budget returns initial plan exactly
        z = gpu_uc.run_use_case(budget=0, seed=11)
        self.assertEqual(z["metrics"]["exts_validation_calls"], 1)
        self.assertEqual(z["metrics"]["exts_best_score"], z["metrics"]["initial_score"])
        self.assertEqual(z["metrics"]["exts_invalid_fraction"], 0.0)

        # Deep nested copy-isolation check
        baseline_copy = copy.deepcopy(out1)
        out1["metrics"]["exts_best_score"] = -999.0
        out1["result"]["exts"]["best_plan"][0]["node_id"] = "CORRUPTED"
        out1["result"]["exts"]["search"]["best_path"].append(9999)
        out1["result"]["exts"]["search"]["decision_counts"]["widen"] = -1
        out2 = gpu_uc.run_use_case(budget=64, seed=11)
        self.assertEqual(out2, baseline_copy)

    def test_invalid_inputs_raise_value_error(self):
        for bad_budget in (-1, True, 1.5, "10"):
            with self.assertRaises(ValueError):
                gpu_uc.run_use_case(budget=bad_budget)  # type: ignore[arg-type]
        for bad_seed in (True, 1.2, "7"):
            with self.assertRaises(ValueError):
                gpu_uc.run_use_case(budget=4, seed=bad_seed)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gpu_uc.ClusterNode("n1", "z1", 0, 10, 1.0, True)
        with self.assertRaises(ValueError):
            gpu_uc.ClusterNode("n1", "z1", 10, 10, math.nan, True)
        with self.assertRaises(ValueError):
            gpu_uc.PipelineLink("a", "a", 1.0)
        sc = gpu_uc.default_scenario()
        bad_sc = gpu_uc.ClusterScenario(
            nodes=sc.nodes, services=sc.services, links=sc.links, initial_plan=()
        )
        with self.assertRaises(ValueError):
            gpu_uc.run_use_case(budget=4, seed=1, scenario=bad_sc)
        with self.assertRaises(ValueError):
            gpu_uc.propose_placement((), random.Random(1), sc)
        malformed_gpu = (gpu_uc.ServicePlacement(["router"], "gpu-a1"),) + sc.initial_plan[1:]  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gpu_uc.propose_placement(malformed_gpu, random.Random(1), sc)


class TestReleaseRolloutPlanner(unittest.TestCase):
    def test_exact_initial_score_and_objective_deltas(self):
        sc = rollout_uc.default_scenario()
        details = rollout_uc.evaluate_rollout_details(sc.initial_plan, sc)
        self.assertIsNotNone(details)
        assert details is not None
        # Manual computation for default initial plan:
        # makespan = 14 (webhook-relay 12..14) -> 2.5*14 = 35.0
        # drift: auth-db 3*|0-0|=0, token-svc 3*|4-3|=3, billing-ledger 4*|3-2|=4,
        #        checkout-api 4*|8-6|=8, catalog-index 2*|6-1|=10,
        #        edge-gateway 3*|10-8|=6, webhook-relay 2*|12-4|=16 -> sum=47 -> 1.5*47 = 70.5
        # overhead: 6*canary(2.5) + 1*blue_green(1.2) = 16.2 -> 2.0*16.2 = 32.4
        # peak_risk: windows 4,5 have token-svc(3.5*0.7=2.45) + billing-ledger(4.8*0.7=3.36) = 5.81 -> 2*5.81=11.62
        # score = 200 - 35.0 - 70.5 - 32.4 - 11.62 = 50.48
        self.assertEqual(details["makespan_windows"], 14)
        self.assertAlmostEqual(details["target_drift_penalty"], 47.0, places=6)
        self.assertAlmostEqual(details["track_overhead_penalty"], 16.2, places=6)
        self.assertAlmostEqual(details["peak_concurrent_risk"], 5.81, places=6)
        self.assertAlmostEqual(details["score"], 50.48, places=6)
        self.assertEqual(details["score"], _independent_rollout_oracle(sc.initial_plan, sc))

        # Single-change delta: switch webhook-relay from canary (2.5) to rolling (0.0) at window 12..14
        # (alone in windows 12..14 so risk 2.2 < peak 5.81 -> ONLY overhead changes by -2.5 -> +5.0 score!)
        switched = tuple(
            s._replace(track="rolling") if s.service_id == "webhook-relay" else s
            for s in sc.initial_plan
        )
        d2 = rollout_uc.evaluate_rollout_details(switched, sc)
        self.assertIsNotNone(d2)
        assert d2 is not None
        self.assertAlmostEqual(d2["score"] - details["score"], 5.0, places=6)

        # Move webhook-relay to start=6 (6..8, alone in squad edge, catalog-index is 6..8 blue_green risk=2.21,
        # webhook-relay rolling risk=2.2 -> sum 4.41 <= 5.81; makespan drops 14->12 (-5.0),
        # drift drops from 2*|12-4|=16 to 2*|6-4|=4 (-12 * 1.5 = -18.0) -> +23.0 on top of +5.0!)
        pulled = tuple(
            s._replace(track="rolling", start=6) if s.service_id == "webhook-relay" else s
            for s in sc.initial_plan
        )
        d3 = rollout_uc.evaluate_rollout_details(pulled, sc)
        self.assertIsNotNone(d3)
        assert d3 is not None
        self.assertEqual(d3["makespan_windows"], 12)
        self.assertAlmostEqual(d3["score"] - d2["score"], 23.0, places=6)
        self.assertEqual(d3["score"], _independent_rollout_oracle(pulled, sc))

    def test_isolated_negative_constraints_and_oracle_guards(self):
        tracks = (
            rollout_uc.TrackSpec("canary", 0.5, 2.0, max_concurrent=1),
            rollout_uc.TrackSpec("rolling", 1.0, 0.0, max_concurrent=3),
        )
        svcs = (
            rollout_uc.RolloutService("a", "sq1", 2, 0, 2, 3.0, ("canary", "rolling"), frozenset({6})),
            rollout_uc.RolloutService("b", "sq2", 2, 3, 2, 3.0, ("canary", "rolling"), frozenset()),
            rollout_uc.RolloutService("c", "sq1", 2, 4, 2, 3.0, ("canary",), frozenset()),
        )
        deps = (rollout_uc.DependencyEdge("a", "b", bake_windows=1),)
        valid = (
            rollout_uc.RolloutSlot("a", "rolling", 0, 2),
            rollout_uc.RolloutSlot("b", "rolling", 3, 2),
            rollout_uc.RolloutSlot("c", "canary", 5, 2),
        )
        sc = rollout_uc.RolloutScenario(
            horizon=10,
            max_concurrent_risk=5.0,
            tracks=tracks,
            services=svcs,
            dependencies=deps,
            initial_plan=valid,
        )
        self.assertIsNotNone(rollout_uc.validate_rollout(valid, sc))
        self.assertIsNotNone(_independent_rollout_oracle(valid, sc))

        negatives = [
            # 1. Missing service
            valid[:-1],
            # 2. Wrong duration
            (rollout_uc.RolloutSlot("a", "rolling", 0, 3), valid[1], valid[2]),
            # 3. Bool start disguised as int
            (rollout_uc.RolloutSlot("a", "rolling", False, 2), valid[1], valid[2]),  # type: ignore[arg-type]
            # 4. Horizon overflow
            (valid[0], valid[1], rollout_uc.RolloutSlot("c", "canary", 9, 2)),
            # 5. Disallowed track ONLY (c only allows canary)
            (valid[0], valid[1], rollout_uc.RolloutSlot("c", "rolling", 5, 2)),
            # 6. Blackout violation ONLY (a blackout includes 6; move b to 9? no, put a at 5..7, b at 8..10, c at 0..2)
            (
                rollout_uc.RolloutSlot("a", "rolling", 5, 2),
                rollout_uc.RolloutSlot("b", "rolling", 8, 2),
                rollout_uc.RolloutSlot("c", "canary", 0, 2),
            ),
            # 7. Bake-time DAG precedence violation ONLY (a ends 2, bake=1 -> b at 2 violates bake!)
            (
                rollout_uc.RolloutSlot("a", "rolling", 0, 2),
                rollout_uc.RolloutSlot("b", "rolling", 2, 2),
                rollout_uc.RolloutSlot("c", "canary", 5, 2),
            ),
            # 8. Squad exclusivity violation ONLY (a & c both sq1; risk 3.0 + 1.5 = 4.5 <= 5.0, tracks differ!)
            (
                rollout_uc.RolloutSlot("a", "rolling", 0, 2),
                rollout_uc.RolloutSlot("b", "rolling", 3, 2),
                rollout_uc.RolloutSlot("c", "canary", 0, 2),
            ),
            # 9. Track concurrency violation ONLY (b & c both canary at 5..7: max_concurrent=1, risk=1.5+1.5=3.0<=5.0, sq2!=sq1!)
            (
                rollout_uc.RolloutSlot("a", "rolling", 0, 2),
                rollout_uc.RolloutSlot("b", "canary", 5, 2),
                rollout_uc.RolloutSlot("c", "canary", 5, 2),
            ),
            # 10. Blast-radius cap violation ONLY (a & b both rolling at 0..2? dep blocks; instead remove dep in custom check below)
        ]
        for bad in negatives:
            self.assertIsNone(rollout_uc.validate_rollout(bad, sc), f"expected invalid: {bad}")
            self.assertIsNone(_independent_rollout_oracle(bad, sc), f"oracle should reject: {bad}")

        # Isolated blast-radius cap test (no dep, distinct squads, rolling max_concurrent=3, risk=3+3=6 > 5)
        sc_no_dep = rollout_uc.RolloutScenario(
            horizon=10,
            max_concurrent_risk=5.0,
            tracks=tracks,
            services=svcs,
            dependencies=(),
            initial_plan=valid,
        )
        risk_overflow = (
            rollout_uc.RolloutSlot("a", "rolling", 0, 2),
            rollout_uc.RolloutSlot("b", "rolling", 0, 2),
            rollout_uc.RolloutSlot("c", "canary", 5, 2),
        )
        self.assertIsNone(rollout_uc.validate_rollout(risk_overflow, sc_no_dep))
        self.assertIsNone(_independent_rollout_oracle(risk_overflow, sc_no_dep))

    def test_cycle_detection_and_invalid_constructors(self):
        tracks = (rollout_uc.TrackSpec("rolling", 1.0, 0.0, 2),)
        svcs = (
            rollout_uc.RolloutService("a", "sq1", 1, 0, 1, 1.0, ("rolling",)),
            rollout_uc.RolloutService("b", "sq2", 1, 1, 1, 1.0, ("rolling",)),
        )
        plan = (
            rollout_uc.RolloutSlot("a", "rolling", 0, 1),
            rollout_uc.RolloutSlot("b", "rolling", 1, 1),
        )
        with self.assertRaises(ValueError):
            rollout_uc.RolloutScenario(
                horizon=6,
                max_concurrent_risk=5.0,
                tracks=tracks,
                services=svcs,
                dependencies=(
                    rollout_uc.DependencyEdge("a", "b", 0),
                    rollout_uc.DependencyEdge("b", "a", 0),
                ),
                initial_plan=plan,
            )
        with self.assertRaises(ValueError):
            rollout_uc.run_use_case(budget=-1, seed=1)
        with self.assertRaises(ValueError):
            rollout_uc.run_use_case(budget=True, seed=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rollout_uc.RolloutService("a", "sq1", 1, 0, 1, 1.0, "ab")  # type: ignore[arg-type]
        sc_def = rollout_uc.default_scenario()
        for bad_slot in (
            rollout_uc.RolloutSlot(["auth-db"], "canary", 0, 2),  # type: ignore[arg-type]
            rollout_uc.RolloutSlot("auth-db", "canary", "bad", 2),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                rollout_uc.propose_rollout((bad_slot,) + sc_def.initial_plan[1:], random.Random(2), sc_def)

    def test_propose_operators_and_end_to_end_differentiation(self):
        sc = rollout_uc.default_scenario()
        rng = random.Random(7)
        snap = repr(sc.initial_plan)
        edit_kinds = set()
        for _ in range(150):
            cand = rollout_uc.propose_rollout(sc.initial_plan, rng, sc)
            diffs = [(a, b) for a, b in zip(sc.initial_plan, cand) if a != b]
            self.assertIn(len(diffs), (1, 2))
            if len(diffs) == 2:
                edit_kinds.add("swap")
            elif diffs[0][0].track != diffs[0][1].track:
                edit_kinds.add("track")
            else:
                edit_kinds.add("shift_or_tighten")
        self.assertEqual(edit_kinds, {"swap", "track", "shift_or_tighten"})
        self.assertEqual(repr(sc.initial_plan), snap)

        out1 = rollout_uc.run_use_case(budget=64, seed=13)
        m = out1["metrics"]
        self.assertEqual(m["exts_validation_calls"], 65)
        self.assertEqual(m["uct_validation_calls"], 65)
        self.assertGreater(m["exts_best_score"], m["initial_score"])
        self.assertGreater(m["uct_best_score"], m["initial_score"])
        self.assertGreater(m["exts_best_score"], m["uct_best_score"])
        self.assertGreater(m["exts_max_depth"], m["uct_max_depth"])

        for key in ("exts", "uct"):
            plan = tuple(rollout_uc.RolloutSlot(**s) for s in out1["result"][key]["best_plan"])
            self.assertEqual(_independent_rollout_oracle(plan, sc), out1["result"][key]["details"]["score"])

        # Deep copy isolation
        baseline_copy = copy.deepcopy(out1)
        out1["result"]["exts"]["best_plan"][0]["start"] = 999
        out1["result"]["uct"]["search"]["best_path"].clear()
        out2 = rollout_uc.run_use_case(budget=64, seed=13)
        self.assertEqual(out2, baseline_copy)


class TestRagPipelineTuner(unittest.TestCase):
    def test_exact_sla_math_and_ir_component_sensitivity(self):
        sc = rag_uc.default_scenario()
        d_init = rag_uc.evaluate_pipeline_details(sc.initial_plan, sc)
        self.assertIsNotNone(d_init)
        assert d_init is not None
        oracle_init = _independent_rag_oracle(sc.initial_plan, sc)
        self.assertIsNotNone(oracle_init)
        assert oracle_init is not None
        for k, v in oracle_init.items():
            self.assertAlmostEqual(d_init[k], v, places=6)

        # Verify hybrid fusion strictly beats pure lexical (fusion_pct=100) on the mixed corpus
        # and matches the full independent IR + score oracle on every metric.
        hybrid = tuple(
            s._replace(value=45) if s.param == "fusion_pct" else s
            for s in sc.initial_plan
        )
        d_hybrid = rag_uc.evaluate_pipeline_details(hybrid, sc)
        oracle_hybrid = _independent_rag_oracle(hybrid, sc)
        self.assertIsNotNone(d_hybrid)
        self.assertIsNotNone(oracle_hybrid)
        assert d_hybrid is not None and oracle_hybrid is not None
        for k, v in oracle_hybrid.items():
            self.assertAlmostEqual(d_hybrid[k], v, places=6)
        self.assertGreater(d_hybrid["mean_ndcg"], d_init["mean_ndcg"])
        self.assertGreater(d_hybrid["score"], d_init["score"])

        # Verify overlap helps boundary-sensitive documents and matches full oracle
        base_256 = (
            rag_uc.StageSetting("chunk_tokens", 256),
            rag_uc.StageSetting("overlap_pct", 0),
            rag_uc.StageSetting("bm25_k", 6),
            rag_uc.StageSetting("dense_k", 6),
            rag_uc.StageSetting("fusion_pct", 45),
            rag_uc.StageSetting("rerank_top_k", 6),
            rag_uc.StageSetting("context_chunks", 3),
        )
        with_overlap = tuple(
            s._replace(value=20) if s.param == "overlap_pct" else s
            for s in base_256
        )
        d_no_ov = rag_uc.evaluate_pipeline_details(base_256, sc)
        d_ov = rag_uc.evaluate_pipeline_details(with_overlap, sc)
        o_no_ov = _independent_rag_oracle(base_256, sc)
        o_ov = _independent_rag_oracle(with_overlap, sc)
        self.assertIsNotNone(d_no_ov)
        self.assertIsNotNone(d_ov)
        assert d_no_ov is not None and d_ov is not None and o_no_ov is not None and o_ov is not None
        self.assertAlmostEqual(d_no_ov["score"], o_no_ov["score"], places=6)
        self.assertAlmostEqual(d_ov["score"], o_ov["score"], places=6)
        self.assertGreater(d_ov["mean_recall"], d_no_ov["mean_recall"])
        self.assertGreater(d_ov["index_memory_mb"], d_no_ov["index_memory_mb"])

        # Analytical hand-computed 2-doc, 1-query fixture verifying EVERY objective weight:
        # NDCG_WEIGHT (0.65), RECALL_WEIGHT (0.35), LATENCY_MARGIN_PENALTY (6.0), TOKEN_MARGIN_PENALTY (4.0).
        docs_hand = (
            rag_uc.DocumentRecord("d1", ("alpha",), (1.0, 0.0), 256, False),
            rag_uc.DocumentRecord("d2", ("beta",), (0.0, 1.0), 256, False),
        )
        queries_hand = (
            rag_uc.EvalQuery("q1", ("alpha",), (1.0, 0.0), (("d1", 3.0), ("d2", 1.0))),
        )
        plan_hand = (
            rag_uc.StageSetting("chunk_tokens", 256),
            rag_uc.StageSetting("overlap_pct", 0),
            rag_uc.StageSetting("bm25_k", 2),
            rag_uc.StageSetting("dense_k", 2),
            rag_uc.StageSetting("fusion_pct", 50 if 50 in rag_uc.PARAM_LADDERS["fusion_pct"] else 45),
            rag_uc.StageSetting("rerank_top_k", 2),
            rag_uc.StageSetting("context_chunks", 2),
        )
        slas_hand = rag_uc.PipelineSLAs(max_p95_latency_ms=100.0, max_context_tokens=1024, max_index_memory_mb=500.0)
        sc_hand = rag_uc.RetrievalScenario(docs_hand, queries_hand, slas_hand, plan_hand)
        d_hand = rag_uc.evaluate_pipeline_details(plan_hand, sc_hand)
        self.assertIsNotNone(d_hand)
        assert d_hand is not None
        # Both docs fit perfectly (fit=1.0) and rank [d1, d2], so mean_ndcg=1.0 and mean_recall=1.0.
        # context_tokens = 2 * 256 = 512 -> token_ratio = 512 / 1024 = 0.5 -> token penalty = 4.0 * 0.5 = 2.0.
        # p95_latency_ms = 12 + 1.1*2 + 2.3*2 + 4.8*2 + 0.018*512 = 37.616 -> lat_ratio = 0.37616 -> lat penalty = 6.0 * 0.37616 = 2.25696.
        # Expected exact score = 100*(0.65*1.0 + 0.35*1.0) - 2.25696 - 2.0 = 95.74304.
        self.assertAlmostEqual(d_hand["mean_ndcg"], 1.0, places=6)
        self.assertAlmostEqual(d_hand["mean_recall"], 1.0, places=6)
        self.assertAlmostEqual(d_hand["p95_latency_ms"], 37.616, places=6)
        self.assertAlmostEqual(d_hand["score"], 95.74304, places=6)

        # Single-term latency margin delta: increase bm25_k 2 -> 4 (same 2 docs, identical IR & tokens, +2.2ms latency)
        plan_more_bm25 = tuple(s._replace(value=4) if s.param == "bm25_k" else s for s in plan_hand)
        d_more_bm25 = rag_uc.evaluate_pipeline_details(plan_more_bm25, sc_hand)
        self.assertIsNotNone(d_more_bm25)
        assert d_more_bm25 is not None
        self.assertAlmostEqual(d_more_bm25["score"] - d_hand["score"], -6.0 * (2.2 / 100.0), places=6)

        # Single-term token margin delta: double max_context_tokens 1024 -> 2048 (halves token_ratio 0.5 -> 0.25 -> +1.0 score)
        sc_double_tok = rag_uc.RetrievalScenario(
            docs_hand,
            queries_hand,
            rag_uc.PipelineSLAs(max_p95_latency_ms=100.0, max_context_tokens=2048, max_index_memory_mb=500.0),
            plan_hand,
        )
        d_double_tok = rag_uc.evaluate_pipeline_details(plan_hand, sc_double_tok)
        self.assertIsNotNone(d_double_tok)
        assert d_double_tok is not None
        self.assertAlmostEqual(d_double_tok["score"] - d_hand["score"], 1.0, places=6)

        # Single-term recall delta: make d1 boundary_sensitive with overlap_pct=0 -> fit(d1)=0.80,
        # ranking stays [d1, d2] (so mean_ndcg stays 1.0!) while captured recall mass drops from 4.0/4.0=1.0
        # to (3.0*0.8 + 1.0*1.0)/4.0 = 0.85 -> score drops by exactly 100 * 0.35 * 0.15 = 5.25!
        docs_bnd = (
            rag_uc.DocumentRecord("d1", ("alpha",), (1.0, 0.0), 256, True),
            rag_uc.DocumentRecord("d2", ("beta",), (0.0, 1.0), 256, False),
        )
        sc_bnd = rag_uc.RetrievalScenario(docs_bnd, queries_hand, slas_hand, plan_hand)
        d_bnd = rag_uc.evaluate_pipeline_details(plan_hand, sc_bnd)
        self.assertIsNotNone(d_bnd)
        assert d_bnd is not None
        self.assertAlmostEqual(d_bnd["mean_ndcg"], 1.0, places=6)
        self.assertAlmostEqual(d_bnd["mean_recall"], 0.85, places=6)
        self.assertAlmostEqual(d_bnd["score"] - d_hand["score"], -5.25, places=6)

    def test_isolated_negative_sla_and_structural_constraints(self):
        sc = rag_uc.default_scenario()

        def make_plan(**overrides: int) -> rag_uc.PipelinePlan:
            base = {s.param: s.value for s in sc.initial_plan}
            base.update(overrides)
            return tuple(rag_uc.StageSetting(k, base[k]) for k in rag_uc.PARAM_ORDER)

        # Generous-SLA scenario to isolate structural constraints cleanly
        generous = rag_uc.RetrievalScenario(
            documents=sc.documents,
            queries=sc.queries,
            slas=rag_uc.PipelineSLAs(max_p95_latency_ms=500.0, max_context_tokens=8192, max_index_memory_mb=5000.0),
            initial_plan=sc.initial_plan,
        )

        # 1. Structural: rerank_top_k > bm25_k + dense_k (bm25=2, dense=2, rerank=6)
        bad_rerank = make_plan(bm25_k=2, dense_k=2, rerank_top_k=6, context_chunks=2)
        self.assertIsNone(rag_uc.validate_pipeline(bad_rerank, generous))
        self.assertIsNone(_independent_rag_oracle(bad_rerank, generous))

        # 2. Structural: context_chunks > rerank_top_k (rerank=2, context=3)
        bad_ctx = make_plan(bm25_k=4, dense_k=4, rerank_top_k=2, context_chunks=3)
        self.assertIsNone(rag_uc.validate_pipeline(bad_ctx, generous))
        self.assertIsNone(_independent_rag_oracle(bad_ctx, generous))

        # 3. Structural: effective stride < 96 (chunk=128, overlap=30 -> 89.6 < 96)
        bad_stride = make_plan(chunk_tokens=128, overlap_pct=30)
        self.assertIsNone(rag_uc.validate_pipeline(bad_stride, generous))
        self.assertIsNone(_independent_rag_oracle(bad_stride, generous))

        # 4. Hard SLA: index_memory_mb overflow ONLY (lat & tokens generous)
        mem_tight = rag_uc.RetrievalScenario(
            documents=sc.documents,
            queries=sc.queries,
            slas=rag_uc.PipelineSLAs(max_p95_latency_ms=500.0, max_context_tokens=8192, max_index_memory_mb=300.0),
            initial_plan=sc.initial_plan,
        )
        bad_mem = make_plan(chunk_tokens=128, overlap_pct=20)  # stride=102.4>=96, mem=85+450+3.6=538.6>300
        self.assertIsNone(rag_uc.validate_pipeline(bad_mem, mem_tight))
        self.assertIsNone(_independent_rag_oracle(bad_mem, mem_tight))

        # 5. Hard SLA: context_tokens overflow ONLY (lat & memory generous)
        tok_tight = rag_uc.RetrievalScenario(
            documents=sc.documents,
            queries=sc.queries,
            slas=rag_uc.PipelineSLAs(max_p95_latency_ms=500.0, max_context_tokens=1024, max_index_memory_mb=5000.0),
            initial_plan=sc.initial_plan,
        )
        bad_tok = make_plan(chunk_tokens=512, rerank_top_k=4, context_chunks=3)  # 1536 > 1024
        self.assertIsNone(rag_uc.validate_pipeline(bad_tok, tok_tight))
        self.assertIsNone(_independent_rag_oracle(bad_tok, tok_tight))

        # 6. Hard SLA: p95_latency_ms overflow ONLY (tokens & memory generous)
        lat_tight = rag_uc.RetrievalScenario(
            documents=sc.documents,
            queries=sc.queries,
            slas=rag_uc.PipelineSLAs(max_p95_latency_ms=70.0, max_context_tokens=8192, max_index_memory_mb=5000.0),
            initial_plan=sc.initial_plan,
        )
        bad_lat = make_plan(bm25_k=12, dense_k=12, rerank_top_k=12, context_chunks=2)  # p95 > 110ms > 70ms
        self.assertIsNone(rag_uc.validate_pipeline(bad_lat, lat_tight))
        self.assertIsNone(_independent_rag_oracle(bad_lat, lat_tight))

        # 7. Malformed plans: missing param, off-ladder value, bool value
        for malformed in (
            sc.initial_plan[:-1],
            tuple(
                s._replace(value=999) if s.param == "chunk_tokens" else s
                for s in sc.initial_plan
            ),
            tuple(
                s._replace(value=True) if s.param == "overlap_pct" else s  # type: ignore[arg-type]
                for s in sc.initial_plan
            ),
        ):
            self.assertIsNone(rag_uc.validate_pipeline(malformed, sc))
            self.assertIsNone(_independent_rag_oracle(malformed, sc))

    def test_propose_end_to_end_and_single_doc_degenerate(self):
        sc = rag_uc.default_scenario()
        rng = random.Random(5)
        snap = repr(sc.initial_plan)
        diff_counts = set()
        for _ in range(100):
            cand = rag_uc.propose_pipeline(sc.initial_plan, rng)
            diffs = [i for i, (a, b) in enumerate(zip(sc.initial_plan, cand)) if a != b]
            diff_counts.add(len(diffs))
            self.assertIn(len(diffs), (1, 2))
        self.assertEqual(diff_counts, {1, 2})
        self.assertEqual(repr(sc.initial_plan), snap)

        out1 = rag_uc.run_use_case(budget=64, seed=19)
        m = out1["metrics"]
        self.assertEqual(m["exts_validation_calls"], 65)
        self.assertEqual(m["uct_validation_calls"], 65)
        self.assertGreater(m["exts_best_score"], m["initial_score"])
        self.assertGreater(m["uct_best_score"], m["initial_score"])
        self.assertGreater(m["exts_max_depth"], m["uct_max_depth"])
        for key in ("exts", "uct"):
            plan = tuple(rag_uc.StageSetting(**s) for s in out1["result"][key]["best_plan"])
            oracle = _independent_rag_oracle(plan, sc)
            self.assertIsNotNone(oracle)
            assert oracle is not None
            for metric_k, metric_v in oracle.items():
                self.assertAlmostEqual(metric_v, out1["result"][key]["details"][metric_k], places=6)

        # Deep copy isolation
        baseline_copy = copy.deepcopy(out1)
        out1["result"]["exts"]["best_plan"][0]["value"] = -1
        out1["metrics"]["exts_mean_ndcg"] = -1.0
        out2 = rag_uc.run_use_case(budget=64, seed=19)
        self.assertEqual(out2, baseline_copy)

        # Single-document, single-query degenerate scenario
        tiny = rag_uc.RetrievalScenario(
            documents=(rag_uc.DocumentRecord("d1", ("alpha",), (1.0, 0.0), 256, False),),
            queries=(rag_uc.EvalQuery("q1", ("alpha",), (1.0, 0.0), (("d1", 2.0),)),),
            slas=sc.slas,
            initial_plan=sc.initial_plan,
        )
        tiny_out = rag_uc.run_use_case(budget=8, seed=3, scenario=tiny)
        self.assertEqual(tiny_out["metrics"]["exts_validation_calls"], 9)
        self.assertTrue(math.isfinite(tiny_out["metrics"]["exts_best_score"]))

        # Invalid constructors (including bare str passed to sequence-of-strings fields)
        with self.assertRaises(ValueError):
            rag_uc.DocumentRecord("d1", ("a",), (0.0, 0.0), 256)
        with self.assertRaises(ValueError):
            rag_uc.DocumentRecord("d1", "jwt", (1.0, 0.0), 256)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rag_uc.EvalQuery("q1", "jwt", (1.0, 0.0), (("d1", 1.0),))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rag_uc.PipelineSLAs(0.0, 1024, 400.0)
        with self.assertRaises(ValueError):
            rag_uc.propose_pipeline((), random.Random(1))


class TestRunnerBenchmarksAndDeterminism(unittest.TestCase):
    def test_run_all_use_cases_and_cli(self):
        payload = run_all_use_cases(budget=16, seed=7)
        self.assertEqual(len(payload["use_cases"]), 3)
        slugs = [u["slug"] for u in payload["use_cases"]]
        self.assertEqual(slugs, [m.SLUG for m in USE_CASE_MODULES])

        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        proc = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--budget", "16", "--seed", "7"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed, payload)

        # Single-case filter works
        proc_single = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--case", "gpu_cluster_placement", "--budget", "8"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc_single.returncode, 0, proc_single.stderr)
        parsed_single = json.loads(proc_single.stdout)
        self.assertEqual([u["slug"] for u in parsed_single["use_cases"]], ["gpu_cluster_placement"])

        # Negative budget exits non-zero
        bad = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--budget", "-1"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)

    def test_pythonhashseed_determinism_use_cases_and_benchmarks(self):
        outputs_uc: list[str] = []
        outputs_bench_quality: list[list[dict]] = []
        for hseed in ("1", "42"):
            env = dict(os.environ)
            env["PYTHONUTF8"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONHASHSEED"] = hseed

            p_uc = subprocess.run(
                [sys.executable, "-B", "-m", "use_cases", "--json", "--budget", "24", "--seed", "7"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_uc.returncode, 0, p_uc.stderr)
            outputs_uc.append(p_uc.stdout)

            p_bench = subprocess.run(
                [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "2", "--seed", "7", "--budget", "16"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_bench.returncode, 0, p_bench.stderr)
            parsed = json.loads(p_bench.stdout)
            outputs_bench_quality.append([entry["quality_metrics"] for entry in parsed["benchmarks"]])

        self.assertEqual(outputs_uc[0], outputs_uc[1])
        self.assertEqual(outputs_bench_quality[0], outputs_bench_quality[1])

    def test_benchmark_percentile_and_tracemalloc_watermark_isolation(self):
        # Exact percentile math
        self.assertAlmostEqual(bench_use_cases.percentile([1.0, 2.0, 3.0, 4.0], 0.50), 2.5, places=9)
        self.assertAlmostEqual(bench_use_cases.percentile([1.0, 2.0, 3.0, 4.0], 0.95), 3.85, places=9)
        with self.assertRaises(ValueError):
            bench_use_cases.percentile([], 0.5)
        with self.assertRaises(ValueError):
            bench_use_cases.percentile([1.0], 1.5)

        # Verify tracemalloc is stopped cleanly when caller was not tracing
        was_tracing = tracemalloc.is_tracing()
        if was_tracing:
            tracemalloc.stop()
        try:
            kb = bench_use_cases.measure_peak_memory_kb(lambda: list(range(200)))
            self.assertGreater(kb, 0.0)
            self.assertFalse(tracemalloc.is_tracing())

            # Watermark isolation guard: allocate & free 4 MiB while tracemalloc is active,
            # then confirm measure_peak_memory_kb and run_benchmarks reset_peak() so the
            # prior 4096 KiB watermark NEVER contaminates reported peak_memory_kb.
            tracemalloc.start()
            spike = bytearray(4 * 1024 * 1024)
            self.assertGreater(len(spike), 0)
            del spike
            _, pre_peak = tracemalloc.get_traced_memory()
            self.assertGreaterEqual(pre_peak, 4 * 1024 * 1024)

            isolated_kb = bench_use_cases.measure_peak_memory_kb(lambda: [i * 2 for i in range(400)])
            self.assertGreater(isolated_kb, 0.0)
            self.assertLess(isolated_kb, 512.0)
            self.assertTrue(tracemalloc.is_tracing())

            # Live-allocation baseline isolation guard: holding a still-referenced 2 MiB buffer
            # across measure_peak_memory_kb must not inflate incremental peak_memory_kb.
            live_buf = bytearray(2 * 1024 * 1024)
            try:
                live_isolated_kb = bench_use_cases.measure_peak_memory_kb(lambda: [i * 2 for i in range(400)])
                self.assertGreater(live_isolated_kb, 0.0)
                self.assertLess(live_isolated_kb, 512.0)
            finally:
                del live_buf

            # Re-spike 4 MiB right before run_benchmarks and confirm every benchmark entry stays isolated
            spike2 = bytearray(4 * 1024 * 1024)
            del spike2
            bench_data = bench_use_cases.run_benchmarks(runs=2, seed=7, budget=12)
            for entry in bench_data["benchmarks"]:
                self.assertGreater(entry["peak_memory_kb"], 0.0)
                self.assertLess(entry["peak_memory_kb"], 1024.0)
                self.assertGreater(entry["uct_timing"]["peak_memory_kb"], 0.0)
                self.assertLess(entry["uct_timing"]["peak_memory_kb"], 1024.0)
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            if was_tracing:
                tracemalloc.start()

    def test_benchmark_harness_schema_consistency_and_cli_validation(self):
        b1 = bench_use_cases.run_benchmarks(runs=2, seed=7, budget=24)
        b2 = bench_use_cases.run_benchmarks(runs=2, seed=99, budget=24)

        self.assertEqual(len(b1["benchmarks"]), 3)
        self.assertEqual([e["slug"] for e in b1["benchmarks"]], [m.SLUG for m in USE_CASE_MODULES])

        for entry in b1["benchmarks"]:
            self.assertEqual(entry["runs"], 2)
            self.assertEqual(entry["budget"], 24)
            for timing in (entry, entry["uct_timing"]):
                self.assertGreater(timing["mean_ms"], 0.0)
                self.assertGreater(timing["p50_ms"], 0.0)
                self.assertGreaterEqual(timing["p95_ms"], timing["p50_ms"])
                self.assertGreater(timing["ops_per_sec"], 0.0)
                self.assertGreater(timing["peak_memory_kb"], 0.0)
                expected_ops = 1000.0 / timing["mean_ms"]
                self.assertAlmostEqual(timing["ops_per_sec"], expected_ops, delta=max(1.0, expected_ops * 0.02))

            qm = entry["quality_metrics"]
            self.assertEqual(qm["validation_calls_per_policy"], 25)
            self.assertEqual(qm["exts_wins"] + qm["uct_wins"] + qm["ties"], qm["eval_seeds"])
            # Prove ExTS and fixed-width UCT genuinely execute distinct policies inside benchmarks
            self.assertGreater(qm["exts_wins"] + qm["uct_wins"], 0)
            self.assertNotEqual(qm["exts_mean_best_score"], qm["uct_mean_best_score"])
            self.assertGreater(qm["exts_mean_max_depth"], qm["uct_mean_max_depth"])
            scaling_at_budget = [s for s in qm["budget_scaling"] if s["budget"] == 24]
            self.assertEqual(len(scaling_at_budget), 1)
            self.assertEqual(scaling_at_budget[0]["exts_mean_best_score"], qm["exts_mean_best_score"])
            self.assertEqual(scaling_at_budget[0]["uct_mean_best_score"], qm["uct_mean_best_score"])

        # Different seeds produce different quality panels
        q1 = [e["quality_metrics"]["exts_mean_best_score"] for e in b1["benchmarks"]]
        q2 = [e["quality_metrics"]["exts_mean_best_score"] for e in b2["benchmarks"]]
        self.assertNotEqual(q1, q2)

        # Invalid args rejected
        for bad_kwargs in (
            {"runs": 0},
            {"runs": -2},
            {"runs": True},
            {"budget": -1},
            {"seed": 1.5},
        ):
            with self.assertRaises(ValueError):
                bench_use_cases.run_benchmarks(**bad_kwargs)  # type: ignore[arg-type]

        # CLI validation
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        ok_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "1", "--seed", "7", "--budget", "8"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(ok_cli.returncode, 0, ok_cli.stderr)
        parsed = json.loads(ok_cli.stdout)
        self.assertEqual(len(parsed["benchmarks"]), 3)

        bad_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)


if __name__ == "__main__":
    unittest.main()
