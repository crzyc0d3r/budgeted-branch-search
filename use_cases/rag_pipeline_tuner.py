"""SLA-constrained hybrid retrieval pipeline tuning using budgeted branch search.

Tunes a 7-parameter hybrid BM25 + dense + reranking retrieval pipeline against
a deterministic multi-topic evaluation corpus under hard p95 latency, context
token budget, and vector-index memory SLAs. Compares ExTS against fixed-width
UCT under equal offline evaluation budgets.
"""
from __future__ import annotations

import math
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

SLUG = "rag_pipeline_tuner"
TITLE = "SLA-Constrained Hybrid Retrieval Pipeline Tuner"
SUMMARY = (
    "Tune hybrid lexical-dense retrieval and rerank pipeline parameters on an "
    "offline IR corpus under strict latency, token, and memory SLAs using ExTS vs UCT."
)

PARAM_LADDERS: dict[str, tuple[int, ...]] = {
    "chunk_tokens": (128, 192, 256, 384, 512),
    "overlap_pct": (0, 10, 20, 30, 40),
    "bm25_k": (2, 4, 6, 8, 12, 16),
    "dense_k": (2, 4, 6, 8, 12, 16),
    "fusion_pct": (0, 15, 30, 45, 60, 75, 90, 100),
    "rerank_top_k": (2, 4, 6, 8, 10, 12),
    "context_chunks": (2, 3, 4, 5, 6),
}
PARAM_ORDER: tuple[str, ...] = tuple(PARAM_LADDERS.keys())

NDCG_WEIGHT = 0.65
RECALL_WEIGHT = 0.35
LATENCY_MARGIN_PENALTY = 6.0
TOKEN_MARGIN_PENALTY = 4.0
MIN_EFFECTIVE_STRIDE = 96.0


class StageSetting(NamedTuple):
    """Immutable value for one discrete retrieval pipeline knob."""

    param: str
    value: int


PipelinePlan = tuple[StageSetting, ...]


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """Offline corpus document with lexical terms, dense vector, and chunking sensitivity."""

    doc_id: str
    terms: tuple[str, ...]
    embedding: tuple[float, ...]
    optimal_chunk_tokens: int
    boundary_sensitive: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.doc_id, str) or not self.doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        if isinstance(self.terms, (str, bytes)):
            raise ValueError("terms must be a sequence of strings, not a bare string")
        terms = tuple(self.terms)
        if not terms or not all(isinstance(t, str) and t.strip() for t in terms):
            raise ValueError("terms must be a non-empty sequence of non-empty strings")
        object.__setattr__(self, "terms", terms)

        emb = tuple(require_finite_float(x, "embedding element") for x in self.embedding)
        if not emb or math.sqrt(sum(x * x for x in emb)) <= 0.0:
            raise ValueError("embedding must be a non-zero finite vector")
        object.__setattr__(self, "embedding", emb)

        require_pos_int(self.optimal_chunk_tokens, "optimal_chunk_tokens")
        if not isinstance(self.boundary_sensitive, bool):
            raise ValueError("boundary_sensitive must be a bool")


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """Evaluation query with lexical tokens, dense vector, and graded relevance labels."""

    query_id: str
    terms: tuple[str, ...]
    embedding: tuple[float, ...]
    relevant_docs: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("query_id must be a non-empty string")
        if isinstance(self.terms, (str, bytes)):
            raise ValueError("query terms must be a sequence of strings, not a bare string")
        terms = tuple(self.terms)
        if not terms or not all(isinstance(t, str) and t.strip() for t in terms):
            raise ValueError("query terms must be a non-empty sequence of non-empty strings")
        object.__setattr__(self, "terms", terms)

        emb = tuple(require_finite_float(x, "query embedding element") for x in self.embedding)
        if not emb or math.sqrt(sum(x * x for x in emb)) <= 0.0:
            raise ValueError("query embedding must be a non-zero finite vector")
        object.__setattr__(self, "embedding", emb)

        rels: list[tuple[str, float]] = []
        seen: set[str] = set()
        for item in self.relevant_docs:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("each relevant_docs entry must be a (doc_id, grade) pair")
            doc_id, grade = item
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError("relevant doc_id must be a non-empty string")
            if doc_id in seen:
                raise ValueError(f"duplicate relevant doc_id '{doc_id}' in query '{self.query_id}'")
            seen.add(doc_id)
            rels.append((doc_id, require_pos_float(grade, "relevance grade")))
        if not rels:
            raise ValueError("query must specify at least one relevant document")
        object.__setattr__(self, "relevant_docs", tuple(rels))


@dataclass(frozen=True, slots=True)
class PipelineSLAs:
    """Hard operational budgets that every candidate retrieval pipeline must satisfy."""

    max_p95_latency_ms: float
    max_context_tokens: int
    max_index_memory_mb: float

    def __post_init__(self) -> None:
        require_pos_float(self.max_p95_latency_ms, "max_p95_latency_ms")
        require_pos_int(self.max_context_tokens, "max_context_tokens")
        require_pos_float(self.max_index_memory_mb, "max_index_memory_mb")


@dataclass(frozen=True, slots=True)
class RetrievalScenario:
    """Immutable corpus, evaluation queries, SLAs, and starting pipeline config."""

    documents: tuple[DocumentRecord, ...]
    queries: tuple[EvalQuery, ...]
    slas: PipelineSLAs
    initial_plan: PipelinePlan

    def __post_init__(self) -> None:
        docs = tuple(self.documents)
        queries = tuple(self.queries)
        initial_plan = tuple(self.initial_plan)
        object.__setattr__(self, "documents", docs)
        object.__setattr__(self, "queries", queries)
        object.__setattr__(self, "initial_plan", initial_plan)

        if not docs or not all(isinstance(d, DocumentRecord) for d in docs):
            raise ValueError("scenario must contain at least one DocumentRecord")
        if not queries or not all(isinstance(q, EvalQuery) for q in queries):
            raise ValueError("scenario must contain at least one EvalQuery")
        if not isinstance(self.slas, PipelineSLAs):
            raise ValueError("slas must be a PipelineSLAs instance")

        doc_ids = [d.doc_id for d in docs]
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("duplicate doc_id in scenario")
        doc_set = set(doc_ids)

        emb_dim = len(docs[0].embedding)
        for d in docs:
            if len(d.embedding) != emb_dim:
                raise ValueError("all document embeddings must share the same dimension")

        query_ids = [q.query_id for q in queries]
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("duplicate query_id in scenario")
        for q in queries:
            if len(q.embedding) != emb_dim:
                raise ValueError("all query embeddings must match document embedding dimension")
            for rel_doc_id, _ in q.relevant_docs:
                if rel_doc_id not in doc_set:
                    raise ValueError(f"query '{q.query_id}' references unknown doc_id '{rel_doc_id}'")


def _unit_vec(values: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in values))
    return tuple(round(v / norm, 6) for v in values)


def default_scenario() -> RetrievalScenario:
    """Return a deterministic 18-document, 10-query hybrid IR tuning scenario."""
    documents = (
        # Auth & token errors (lexical-heavy error codes + auth topic dim 0)
        DocumentRecord("doc-auth-401", ("err401", "jwt", "expired", "refresh", "oauth", "token"), _unit_vec((0.95, 0.15, 0.05, 0.10, 0.0, 0.05)), 192, True),
        DocumentRecord("doc-auth-403", ("err403", "rbac", "scope", "tenant", "policy", "deny"), _unit_vec((0.88, 0.25, 0.0, 0.15, 0.10, 0.0)), 256, False),
        DocumentRecord("doc-auth-sso", ("saml", "oidc", "federation", "callback", "session", "cookie"), _unit_vec((0.92, 0.10, 0.05, 0.05, 0.20, 0.05)), 256, True),
        # Payments & ledger (dim 1)
        DocumentRecord("doc-pay-idem", ("idempotency", "retry", "charge", "duplicate", "stripe", "webhook"), _unit_vec((0.10, 0.94, 0.12, 0.08, 0.05, 0.05)), 256, True),
        DocumentRecord("doc-pay-settle", ("settlement", "payout", "ach", "reconcile", "ledger", "batch"), _unit_vec((0.05, 0.90, 0.20, 0.05, 0.15, 0.10)), 384, False),
        DocumentRecord("doc-pay-refund", ("refund", "dispute", "chargeback", "partial", "receipt", "ledger"), _unit_vec((0.12, 0.85, 0.10, 0.18, 0.05, 0.15)), 256, False),
        # Distributed storage & replication (dim 2)
        DocumentRecord("doc-db-wal", ("wal", "checkpoint", "fsync", "recovery", "postgres", "replica"), _unit_vec((0.05, 0.10, 0.95, 0.15, 0.08, 0.05)), 256, True),
        DocumentRecord("doc-db-lag", ("replication", "lag", "failover", "quorum", "raft", "leader"), _unit_vec((0.08, 0.05, 0.92, 0.22, 0.12, 0.05)), 256, True),
        DocumentRecord("doc-db-vacuum", ("autovacuum", "bloat", "tuple", "index", "freeze", "xid"), _unit_vec((0.02, 0.08, 0.88, 0.18, 0.05, 0.20)), 384, False),
        # Observability & incident triage (dim 3)
        DocumentRecord("doc-obs-p99", ("tail", "latency", "p99", "trace", "span", "queue"), _unit_vec((0.10, 0.05, 0.15, 0.94, 0.15, 0.05)), 256, True),
        DocumentRecord("doc-obs-oom", ("err137", "oomkill", "cgroup", "rss", "heap", "pod"), _unit_vec((0.05, 0.02, 0.12, 0.91, 0.28, 0.05)), 192, True),
        DocumentRecord("doc-obs-alert", ("slo", "burnrate", "pager", "runbook", "escalation", "incident"), _unit_vec((0.12, 0.10, 0.05, 0.87, 0.18, 0.22)), 256, False),
        # Kubernetes & deployment (dim 4)
        DocumentRecord("doc-k8s-canary", ("canary", "rollout", "traffic", "shift", "ingress", "probe"), _unit_vec((0.15, 0.08, 0.05, 0.20, 0.93, 0.08)), 256, True),
        DocumentRecord("doc-k8s-hpa", ("autoscale", "hpa", "cpu", "throttling", "replica", "burst"), _unit_vec((0.05, 0.05, 0.12, 0.25, 0.90, 0.12)), 256, False),
        DocumentRecord("doc-k8s-net", ("dns", "conntrack", "ebpf", "timeout", "socket", "mesh"), _unit_vec((0.12, 0.04, 0.15, 0.22, 0.88, 0.10)), 192, True),
        # ML serving & vector search (dim 5)
        DocumentRecord("doc-ml-kv", ("kvcache", "vram", "prefill", "decode", "batching", "gpu"), _unit_vec((0.05, 0.05, 0.12, 0.15, 0.12, 0.95)), 256, True),
        DocumentRecord("doc-ml-hnsw", ("hnsw", "recall", "efsearch", "quantize", "vector", "index"), _unit_vec((0.08, 0.02, 0.20, 0.12, 0.05, 0.92)), 256, True),
        DocumentRecord("doc-ml-rerank", ("crossencoder", "rerank", "topn", "precision", "fusion", "bm25"), _unit_vec((0.05, 0.05, 0.08, 0.18, 0.08, 0.90)), 192, False),
    )

    queries = (
        # Exact code + auth semantics
        EvalQuery("q-err401", ("err401", "token", "refresh"), _unit_vec((0.90, 0.10, 0.05, 0.15, 0.05, 0.05)), (("doc-auth-401", 3.0), ("doc-auth-sso", 1.0))),
        # Semantic paraphrase (few lexical hits, strong dense signal)
        EvalQuery("q-login-perm", ("unauthorized", "access", "role"), _unit_vec((0.86, 0.22, 0.02, 0.16, 0.12, 0.02)), (("doc-auth-403", 3.0), ("doc-auth-401", 1.5))),
        # Hybrid payment retry
        EvalQuery("q-dup-charge", ("duplicate", "retry", "charge"), _unit_vec((0.08, 0.92, 0.10, 0.10, 0.05, 0.05)), (("doc-pay-idem", 3.0), ("doc-pay-refund", 1.5))),
        # Semantic payout accounting
        EvalQuery("q-bank-transfer", ("daily", "bank", "clearing"), _unit_vec((0.05, 0.89, 0.22, 0.06, 0.14, 0.10)), (("doc-pay-settle", 3.0), ("doc-pay-refund", 1.0))),
        # Storage recovery
        EvalQuery("q-wal-crash", ("wal", "fsync", "recovery"), _unit_vec((0.05, 0.08, 0.94, 0.16, 0.08, 0.05)), (("doc-db-wal", 3.0), ("doc-db-lag", 1.5))),
        # Consensus failover paraphrase
        EvalQuery("q-primary-down", ("secondary", "election", "delay"), _unit_vec((0.08, 0.06, 0.91, 0.24, 0.12, 0.05)), (("doc-db-lag", 3.0), ("doc-db-wal", 1.5), ("doc-db-vacuum", 1.0))),
        # OOM error code
        EvalQuery("q-err137", ("err137", "cgroup", "pod"), _unit_vec((0.06, 0.04, 0.12, 0.90, 0.30, 0.05)), (("doc-obs-oom", 3.0), ("doc-obs-p99", 1.0), ("doc-k8s-hpa", 1.0))),
        # Progressive rollout
        EvalQuery("q-canary-probe", ("canary", "probe", "ingress"), _unit_vec((0.14, 0.08, 0.05, 0.20, 0.92, 0.08)), (("doc-k8s-canary", 3.0), ("doc-k8s-net", 1.5), ("doc-obs-alert", 1.0))),
        # GPU inference memory
        EvalQuery("q-gpu-batch", ("kvcache", "vram", "batching"), _unit_vec((0.05, 0.05, 0.12, 0.16, 0.12, 0.94)), (("doc-ml-kv", 3.0), ("doc-ml-rerank", 1.0))),
        # Vector search recall paraphrase
        EvalQuery("q-ann-quality", ("approximate", "nearest", "vector"), _unit_vec((0.07, 0.03, 0.18, 0.14, 0.06, 0.92)), (("doc-ml-hnsw", 3.0), ("doc-ml-rerank", 2.0), ("doc-ml-kv", 1.0))),
    )

    slas = PipelineSLAs(
        max_p95_latency_ms=88.0,
        max_context_tokens=1152,
        max_index_memory_mb=400.0,
    )

    # Conservative feasible baseline: oversized chunks, zero overlap, tiny k, pure lexical fusion.
    initial_plan = (
        StageSetting("chunk_tokens", 512),
        StageSetting("overlap_pct", 0),
        StageSetting("bm25_k", 4),
        StageSetting("dense_k", 2),
        StageSetting("fusion_pct", 100),
        StageSetting("rerank_top_k", 2),
        StageSetting("context_chunks", 2),
    )
    return RetrievalScenario(
        documents=documents,
        queries=queries,
        slas=slas,
        initial_plan=initial_plan,
    )


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, dot / (na * nb))


def _chunk_fit_factor(doc: DocumentRecord, chunk_tokens: int, overlap_pct: int) -> float:
    """Compute how well chunk granularity and overlap preserve document evidence."""
    log_ratio = abs(math.log2(chunk_tokens / doc.optimal_chunk_tokens))
    size_fit = max(0.55, 1.0 - 0.18 * log_ratio)
    if doc.boundary_sensitive:
        boundary_fit = 0.80 + 0.20 * min(1.0, overlap_pct / 20.0)
    else:
        boundary_fit = 1.0 - 0.02 * max(0.0, (overlap_pct - 20.0) / 20.0)
    return size_fit * boundary_fit


def _parse_plan_dict(plan: Sequence[StageSetting]) -> dict[str, int] | None:
    if not isinstance(plan, (tuple, list)) or len(plan) != len(PARAM_ORDER):
        return None
    parsed: dict[str, int] = {}
    for entry in plan:
        if not isinstance(entry, StageSetting):
            return None
        if not isinstance(entry.param, str) or type(entry.value) is not int:
            return None
        if entry.param not in PARAM_LADDERS or entry.param in parsed:
            return None
        if entry.value not in PARAM_LADDERS[entry.param]:
            return None
        parsed[entry.param] = entry.value
    if len(parsed) != len(PARAM_ORDER):
        return None
    return parsed


def evaluate_pipeline_details(
    plan: Sequence[StageSetting], scenario: RetrievalScenario
) -> dict[str, Any] | None:
    """Validate SLA/structural constraints and score a retrieval pipeline offline."""
    cfg = _parse_plan_dict(plan)
    if cfg is None:
        return None

    chunk_tokens = cfg["chunk_tokens"]
    overlap_pct = cfg["overlap_pct"]
    bm25_k = cfg["bm25_k"]
    dense_k = cfg["dense_k"]
    fusion_pct = cfg["fusion_pct"]
    rerank_top_k = cfg["rerank_top_k"]
    context_chunks = cfg["context_chunks"]

    # Hard structural constraints.
    if rerank_top_k > bm25_k + dense_k:
        return None
    if context_chunks > rerank_top_k:
        return None
    effective_stride = chunk_tokens * (1.0 - overlap_pct / 100.0)
    if effective_stride < MIN_EFFECTIVE_STRIDE:
        return None

    # Analytical operational cost & SLA checks.
    corpus_scale = 256.0 / effective_stride
    index_memory_mb = 85.0 + 180.0 * corpus_scale + 1.8 * dense_k
    context_tokens = context_chunks * chunk_tokens
    p95_latency_ms = (
        12.0
        + 1.1 * bm25_k
        + 2.3 * dense_k
        + 4.8 * rerank_top_k
        + 0.018 * context_tokens
        + 6.0 * max(0.0, corpus_scale - 1.0)
    )

    if index_memory_mb > scenario.slas.max_index_memory_mb + 1e-9:
        return None
    if context_tokens > scenario.slas.max_context_tokens:
        return None
    if p95_latency_ms > scenario.slas.max_p95_latency_ms + 1e-9:
        return None

    # Precompute corpus IDF and document term sets deterministically.
    n_docs = len(scenario.documents)
    doc_freq: dict[str, int] = {}
    doc_term_sets: dict[str, frozenset[str]] = {}
    doc_fit: dict[str, float] = {}
    for doc in scenario.documents:
        tset = frozenset(doc.terms)
        doc_term_sets[doc.doc_id] = tset
        doc_fit[doc.doc_id] = _chunk_fit_factor(doc, chunk_tokens, overlap_pct)
        for term in tset:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    alpha = fusion_pct / 100.0
    total_ndcg = 0.0
    total_recall = 0.0

    for query in scenario.queries:
        q_terms = frozenset(query.terms)
        q_idf_total = math.fsum(
            math.log(1.0 + n_docs / (1.0 + doc_freq.get(t, 0))) for t in sorted(q_terms)
        )
        q_idf_denom = q_idf_total if q_idf_total > 0.0 else 1.0

        lex_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        for doc in scenario.documents:
            overlap = q_terms & doc_term_sets[doc.doc_id]
            raw_lex = (
                math.fsum(math.log(1.0 + n_docs / (1.0 + doc_freq[t])) for t in sorted(overlap))
                / q_idf_denom
            )
            raw_dense = _cosine(query.embedding, doc.embedding)
            fit = doc_fit[doc.doc_id]
            lex_scores[doc.doc_id] = raw_lex * fit
            dense_scores[doc.doc_id] = raw_dense * (0.75 + 0.25 * fit)

        bm25_top = sorted(
            (d.doc_id for d in scenario.documents),
            key=lambda did: (-lex_scores[did], did),
        )[:bm25_k]
        dense_top = sorted(
            (d.doc_id for d in scenario.documents),
            key=lambda did: (-dense_scores[did], did),
        )[:dense_k]
        candidates = sorted(set(bm25_top) | set(dense_top))

        max_lex = max((lex_scores[did] for did in candidates), default=0.0)
        max_dense = max((dense_scores[did] for did in candidates), default=0.0)

        fused_ranked = sorted(
            candidates,
            key=lambda did: (
                -(
                    alpha * (lex_scores[did] / max_lex if max_lex > 0.0 else 0.0)
                    + (1.0 - alpha) * (dense_scores[did] / max_dense if max_dense > 0.0 else 0.0)
                ),
                did,
            ),
        )[:rerank_top_k]

        # Cross-encoder reranker jointly scores lexical coverage, semantic cosine, and chunk fit.
        reranked = sorted(
            fused_ranked,
            key=lambda did: (
                -(
                    0.48 * lex_scores[did]
                    + 0.42 * dense_scores[did]
                    + 0.10 * doc_fit[did]
                ),
                did,
            ),
        )[:context_chunks]

        rel_map = dict(query.relevant_docs)
        dcg = sum(
            rel_map.get(did, 0.0) / math.log2(rank + 2.0)
            for rank, did in enumerate(reranked)
        )
        ideal_grades = sorted((g for _, g in query.relevant_docs), reverse=True)[:context_chunks]
        idcg = sum(g / math.log2(rank + 2.0) for rank, g in enumerate(ideal_grades))
        ndcg = dcg / idcg if idcg > 0.0 else 0.0

        total_rel_mass = sum(g for _, g in query.relevant_docs)
        captured_mass = sum(rel_map.get(did, 0.0) * doc_fit[did] for did in reranked if did in rel_map)
        recall = min(1.0, captured_mass / total_rel_mass) if total_rel_mass > 0.0 else 0.0

        total_ndcg += ndcg
        total_recall += recall

    n_queries = len(scenario.queries)
    mean_ndcg = total_ndcg / n_queries
    mean_recall = total_recall / n_queries
    latency_ratio = p95_latency_ms / scenario.slas.max_p95_latency_ms
    token_ratio = context_tokens / scenario.slas.max_context_tokens
    score = (
        100.0 * (NDCG_WEIGHT * mean_ndcg + RECALL_WEIGHT * mean_recall)
        - LATENCY_MARGIN_PENALTY * latency_ratio
        - TOKEN_MARGIN_PENALTY * token_ratio
    )
    return {
        "score": round(score, 6),
        "mean_ndcg": round(mean_ndcg, 6),
        "mean_recall": round(mean_recall, 6),
        "p95_latency_ms": round(p95_latency_ms, 6),
        "context_tokens": context_tokens,
        "index_memory_mb": round(index_memory_mb, 6),
        "effective_stride": round(effective_stride, 6),
    }


def validate_pipeline(plan: PipelinePlan, scenario: RetrievalScenario) -> float | None:
    """Return a finite pipeline quality score for SLA-compliant configs, else ``None``."""
    details = evaluate_pipeline_details(plan, scenario)
    return None if details is None else float(details["score"])


def _step_setting(setting: StageSetting, delta: int) -> StageSetting:
    ladder = PARAM_LADDERS[setting.param]
    idx = ladder.index(setting.value)
    new_idx = max(0, min(len(ladder) - 1, idx + delta))
    if new_idx == idx:
        new_idx = idx + 1 if idx == 0 else idx - 1
    return setting._replace(value=ladder[new_idx])


def propose_pipeline(plan: PipelinePlan, rng: Random) -> PipelinePlan:
    """Propose one discrete pipeline edit: single-step, multi-step jump, or SLA tradeoff."""
    if _parse_plan_dict(plan) is None:
        raise ValueError("plan must contain valid retrieval pipeline settings")
    entries = list(plan)

    idx_by_param = {s.param: i for i, s in enumerate(entries)}
    action = rng.choice(("step", "jump", "tradeoff"))

    if action == "step":
        i = rng.randrange(len(entries))
        entries[i] = _step_setting(entries[i], rng.choice((-1, 1)))
    elif action == "jump":
        i = rng.randrange(len(entries))
        ladder = PARAM_LADDERS[entries[i].param]
        options = [v for v in ladder if v != entries[i].value]
        entries[i] = entries[i]._replace(value=rng.choice(options))
    else:
        pair_a, pair_b = rng.choice(
            (
                ("chunk_tokens", "context_chunks"),
                ("dense_k", "rerank_top_k"),
                ("bm25_k", "dense_k"),
                ("chunk_tokens", "overlap_pct"),
            )
        )
        direction = rng.choice((-1, 1))
        ia, ib = idx_by_param[pair_a], idx_by_param[pair_b]
        entries[ia] = _step_setting(entries[ia], direction)
        entries[ib] = _step_setting(entries[ib], -direction)

    return tuple(entries)


def run_use_case(
    budget: int = 64,
    seed: int = 19,
    scenario: RetrievalScenario | None = None,
) -> dict[str, Any]:
    """Run ExTS and fixed-width UCT on the SLA-constrained RAG pipeline tuning problem."""
    budget = require_nonneg_int(budget, "budget")
    seed = require_int(seed, "seed")
    active_scenario = default_scenario() if scenario is None else scenario
    if not isinstance(active_scenario, RetrievalScenario):
        raise ValueError("scenario must be a RetrievalScenario instance")

    initial_details = evaluate_pipeline_details(active_scenario.initial_plan, active_scenario)
    if initial_details is None:
        raise ValueError("scenario initial_plan violates pipeline SLAs or structural constraints")

    def _propose(plan: PipelinePlan, rng: Random) -> PipelinePlan:
        return propose_pipeline(plan, rng)

    def _score(plan: PipelinePlan) -> float | None:
        return validate_pipeline(plan, active_scenario)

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
    exts_details = evaluate_pipeline_details(exts_res.best.plan, active_scenario)
    uct_details = evaluate_pipeline_details(uct_res.best.plan, active_scenario)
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
        "exts_mean_ndcg": exts_details["mean_ndcg"],
        "uct_mean_ndcg": uct_details["mean_ndcg"],
        "exts_mean_recall": exts_details["mean_recall"],
        "uct_mean_recall": uct_details["mean_recall"],
        "exts_p95_latency_ms": exts_details["p95_latency_ms"],
        "uct_p95_latency_ms": uct_details["p95_latency_ms"],
    }

    result = {
        "initial": {
            "details": initial_details,
            "plan": [setting._asdict() for setting in active_scenario.initial_plan],
        },
        "exts": {
            "search": exts_summary,
            "details": exts_details,
            "best_plan": [setting._asdict() for setting in exts_res.best.plan],
        },
        "uct": {
            "search": uct_summary,
            "details": uct_details,
            "best_plan": [setting._asdict() for setting in uct_res.best.plan],
        },
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }
