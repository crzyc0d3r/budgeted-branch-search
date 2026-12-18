# Budgeted branch search

When an agent has only a few chances to validate a proposal, should it refine a promising plan or try a new branch? This project implements the ExTS selection policy and compares it with fixed-width UCT on a morning of meetings. Both policies start with the same feasible schedule and spend the same number of attempts.

## Quickstart

Use Python 3.11 or newer. This example runs entirely in memory, using only the standard library. It requires no keys, downloads or calendar access.

```bash
python -m budgetsearch
python -m budgetsearch --seed 7 --budget 48 --compare
python -m budgetsearch --seed 7 --budget 48 --compare --trace > trace.json
python -m unittest discover -s tests -v
```

With Python 3.12 and the example seed, the initial score is 74. Each policy makes one validation call for the initial plan and 48 more for refinements.

| Policy | Best score | Invalid attempts | Maximum depth | Best path by creation index |
| --- | ---: | ---: | ---: | --- |
| ExTS | 81 | 27 of 48 | 5 | 0 → 1 → 2 → 3 → 20 |
| UCT | 80 | 25 of 48 | 4 | 0 → 1 → 9 → 12 |

These results describe one fixture and seed. Try changing the seed or budget to see how the ranking changes. The best path records accepted proposals leading to the selected schedule. The initial plan wins any tie with a later plan at the same score.

## What the agent changes

Five meetings share participants and three rooms between 09:00 and 13:00. A slot lasts 15 minutes. The agent moves a meeting one slot, changes its room or exchanges two start times. The validator checks the required meeting identities, durations, working hours, capacities, participant availability and room occupancy. Adjacent intervals are allowed. The raw score is 100 minus the sum of each meeting’s absolute displacement from its preferred slot multiplied by its weight.

## Data flow

![Budgeted branch search decides whether to descend or widen, accounts for failed edits and returns the best schedule.](docs/architecture.svg)

## Selection and accounting

Each node tracks its own raw score, total attempts $`n`$, successful attempts $`h`$ and raw rewards from successful expansions below it. A new child starts with no visits. Its own score enters the histories of its ancestors only. Failed proposals cost one attempt and increment visits along the same path without adding a child. The search returns the highest raw score, with stable creation order breaking ties.

### ExTS

1. Normalize a reward $`r`$ using current global score bounds, $`z=(r-r_{\min})/(r_{\max}-r_{\min})`$. Use zero if the bounds coincide. Recompute shaped rewards from raw history whenever the range changes. The temperature is $`T=0.3`$.

```math
\phi(r) = \frac{\exp(z/T)-1}{\exp(1/T)-1}.
```

2. Always allow selection of a leaf. Give an unvisited child priority, then choose the best real child using the success-weighted mean of its shaped rewards. An empty mean contributes zero. For a visited child with $`n \ge 1`$ and parent visit count $`N`$, the selection score is

```math
S = \left(\frac{h}{n}\right)^{\sqrt{2}}\,\overline{\phi(r)} + \frac{\sqrt{N}}{1+n}.
```

3. A non-root internal node may create another child only at or above the global 25th percentile. Child capacity starts at three. At the root or at or above the 75th percentile, increase it by $`\max(0,\lfloor\log_2(n/32)\rfloor)`$ once visits reach 32. Quartiles interpolate linearly at rank $`(m-1)q`$ over the $`m`$ current candidate scores.
4. At a node allowed to branch, let $`f`$ be the mean child visit count, with a minimum of one. Sample $`\max(1,\lfloor fh/n\rfloor)`$ rewards with replacement from this node’s history augmented with its own raw score once. Score this virtual child with the node’s success rate, the sampled shaped mean and exploration term $`\sqrt{n}/(1+f)`$. Widen only on a strict win. Ties descend into the best child.

The sample count follows Algorithm 1’s floor convention. The Appendix I test exhausts all 125 ordered triples from the example’s five-value pool. It checks a real-child score of approximately 0.24474658 and exactly 32 decisions to widen.

### UCT comparison

Fill each internal node to three children before descending. Try unvisited children in order, then maximize the average normalized reward plus $`\sqrt{2\ln(N)/n}`$. Failed attempts count as zero. The baseline and ExTS use equivalent edit generators with equal seeds. An independent generator supplies virtual draws, so sampling does not consume the proposal stream.

### Inspect decisions

The JSON trace is an array of policy reports. Each attempt includes the score scale, ordered decisions, expansion node, created child or null, reward or null, and best score so far. Decisions record the reason, child index, real and virtual scores, fair visit count and sample count where applicable. A budget of zero returns the validated initial plan. The implementation retains complete reward histories for inspection and targets small evaluation budgets.

## Practical Use Cases

Beyond the morning meeting fixture, `budgetsearch.search.run` accepts any immutable candidate tuple (`NamedTuple` entries), proposal callback, and feasibility-gated scoring callback. Three self-contained, offline operational scenarios under `use_cases/` compare ExTS against fixed-width UCT under equal validation budgets:

1. **Multi-Tenant GPU Inference Placement (`use_cases/gpu_cluster_placement.py`)** — Places eight ML inference microservices across five heterogeneous GPU hosts in three availability zones subject to VRAM caps, compute-unit caps, NVLink requirements, and high-availability anti-affinity groups. Exercises `budgetsearch.search.run`, `budgetsearch.policy.Scale`, and `budgetsearch.policy.capacity` to minimize weighted cross-zone pipeline RTT, active hourly cluster cost, and VRAM headroom penalties across high-rejection neighborhood moves (`migrate`, `swap`, `colocate`).
2. **Canary Release Wave Scheduler (`use_cases/release_rollout_planner.py`)** — Schedules seven interdependent production services across 16 maintenance windows and three deployment tracks (`canary`, `blue_green`, `rolling`) subject to DAG bake-time precedence, service blackout windows, on-call squad exclusivity, per-track concurrency caps, and per-window blast-radius ceilings. Uses `budgetsearch.search.run`, `Scale`, and `capacity` over `shift`, `track`, `swap`, and dependency-`tighten` proposals to reduce makespan, target-window drift, track overhead, and peak risk exposure.
3. **SLA-Constrained Hybrid Retrieval Pipeline Tuner (`use_cases/rag_pipeline_tuner.py`)** — Tunes seven discrete retrieval and reranking parameters (`chunk_tokens`, `overlap_pct`, `bm25_k`, `dense_k`, `fusion_pct`, `rerank_top_k`, `context_chunks`) on an offline 18-document, 10-query multi-topic IR corpus. Enforces structural bounds and hard p95 latency, context-token, and index-memory SLAs while optimizing NDCG and graded recall via `budgetsearch.search.run`, `Scale`, and `capacity`.

Run all three use cases offline (or emit machine-readable JSON):

```bash
python -m use_cases
python -m use_cases --json
python -m use_cases --case release_rollout_planner --budget 64 --seed 13 --json
```

## Benchmarks

An offline benchmark harness (`benchmarks/bench_use_cases.py`) measures uncontaminated wall-clock latency (`time.perf_counter`, with scenario setup excluded and warmup outside timing), isolated peak heap allocation (`tracemalloc` with `reset_peak()` in a separate pass), 10-seed ExTS vs UCT solution quality at equal validation budgets, and budget scaling across `32`, `64`, and `96` refinements:

```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 15 --seed 7 --budget 64
```

Measured locally on Python 3.13 (Windows x64, `--runs 15 --seed 7 --budget 64`, 65 total validation calls per policy, 10-seed quality panel):

| Use Case | ExTS mean (ms) | ExTS p50 (ms) | ExTS p95 (ms) | ExTS ops/s | ExTS Peak (KiB) | UCT mean (ms) | Initial Score | ExTS Avg Score | UCT Avg Score | ExTS/UCT/Tie |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu_cluster_placement` | 2.30 | 2.22 | 2.92 | 435.0 | 24.19 | 1.54 | 65.77 | 126.15 | 123.86 | 5 / 4 / 1 |
| `release_rollout_planner` | 2.91 | 2.88 | 3.33 | 343.3 | 28.79 | 2.06 | 50.48 | 73.83 | 70.13 | 7 / 3 / 0 |
| `rag_pipeline_tuner` | 33.77 | 34.62 | 36.15 | 29.6 | 46.83 | 31.85 | 47.72 | 78.92 | 76.82 | 6 / 4 / 0 |

Quality scores and win/loss/tie counts are 100% deterministic for a given `--seed` and `--budget`, while latency and throughput vary with local CPU load. When in-memory scoring is very cheap (`gpu_cluster_placement`, `release_rollout_planner`), ExTS spends ~1.4–1.5x more CPU time per search than UCT due to reward re-shaping and virtual sampling; when candidate validation does heavier work (`rag_pipeline_tuner`), search overhead drops to ~1.07x while reaching deeper refinement paths. As in the paper, relative rankings vary by seed and budget rather than guaranteeing a universal win on every seed.

## Code map

| File | Responsibility |
| --- | --- |
| `budgetsearch/__init__.py` | Package description |
| `budgetsearch/model.py` | Immutable appointment and request types, search records and ancestry |
| `budgetsearch/schedule.py` | Meeting fixture, seeded edits, validation and time display |
| `budgetsearch/policy.py` | Score scaling, quantiles, branch capacity, ExTS and baseline selection |
| `budgetsearch/search.py` | Budget loop, proposal and scoring callbacks, backup and reporting |
| `budgetsearch/__main__.py` | Command-line comparison and JSON trace |
| `use_cases/__init__.py` | Use-case registry and unified batch runner |
| `use_cases/_common.py` | Strict input validation and search-tree summary helpers |
| `use_cases/gpu_cluster_placement.py` | Multi-tenant GPU inference placement scenario and validator |
| `use_cases/release_rollout_planner.py` | Canary release wave scheduling scenario and DAG/risk validator |
| `use_cases/rag_pipeline_tuner.py` | SLA-constrained hybrid retrieval pipeline tuner and offline IR scorer |
| `use_cases/__main__.py` | CLI runner for practical use cases with JSON output |
| `benchmarks/__init__.py` | Benchmark package marker |
| `benchmarks/bench_use_cases.py` | Offline latency, memory, multi-seed quality, and budget-scaling benchmarks |
| `tests/test_policy.py` | Numerical reproduction, shaping, gates and ties |
| `tests/test_schedule.py` | Invalid appointments and immutable edit behavior |
| `tests/test_search.py` | Attempt accounting, deepening, repeatability and CLI reports |
| `tests/test_use_cases.py` | Analytical score, isolated negative constraint, oracle, determinism, and benchmark tests |
| `requirements.txt` | Runtime dependency policy |

## Sources and scope

The search policy follows [Exploit More, Explore Smarter for Budget-Constrained Agentic Search](https://arxiv.org/abs/2608.23848), [sections 3.1–3.3 and Appendices B and I](https://arxiv.org/html/2608.23848v1). See the [published paper](https://aclanthology.org/2026.findings-emnlp.1883/) and [upstream project referenced by the authors](https://github.com/amazon-science/ExTS). This independent implementation uses a local meeting simulator to exercise the selection rules without training or invoking a model. The meeting data, edit operators and fixed-width comparison are demonstration choices.
