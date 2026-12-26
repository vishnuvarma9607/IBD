# Intent-Based Dynamic Graph Architecture — Benchmark Report

## 1. Environment & Methodology

- **Hardware / OS**: Apple M5 (10 cores, 16 GB RAM), macOS (`arm64`)
- **Runtime**: Python `3.12.14` (standard library only; monotonic high-resolution timer `time.perf_counter_ns`, memory via `tracemalloc`)
- **Dataset Seed & Scale**: Deterministic seed `42` across three graph scales:
  - **Small**: `10,000` nodes, `111,926` synapses (`501` disconnected, `2,491` sparse, `6,530` normal, `478` hubs), `67/67` synapse types populated
  - **Medium**: `50,000` nodes, `562,363` synapses (`2,436` disconnected, `12,544` sparse, `32,587` normal, `2,433` hubs), `67/67` synapse types populated
  - **Large**: `100,000` nodes, `1,132,230` synapses (`4,889` disconnected, `24,920` sparse, `65,201` normal, `4,990` hubs), `67/67` synapse types populated
- **Benchmark Workload**: `7` intent categories (`DEFINITION`, `COMPOSITION`, `FUNCTION`, `CAUSE`, `PROCESS`, `RELATIONSHIP`, `LOCATION`), `max_depth = 4`, identical source nodes and underlying datasets across all engines.
- **Measurement Protocol**:
  - **Warm execution**: `2` warm-up runs + `10` measured repetitions per `(dataset, intent)` configuration; median and linear-interpolated p95 reported.
  - **Cold-start execution**: Engine A builds its unified adjacency list from raw synapses and traverses; Engine B/C perform on-demand indexing (forward + reverse) for only the activated repositories and execute the query.
  - **Preprocessing**: Full upfront Engine A adjacency-list build vs full 67-repository forward+reverse index build measured separately.

> **Schema Note**: All `67` canonical synapse types are present in `INTENT_MAPPING`. The mapping specification also lists `depends_on` under `CAUSE`, `RELATIONSHIP`, and `QUANTITY`; since `depends_on` is outside the 67 canonical synapse repositories, repository activation skips it gracefully without error.

---

## 2. Core Benchmark Results (Warm & Cold Execution)

### Small Dataset (`10,000` nodes, `111,926` synapses)

| Engine | Warm Median (ms) | Warm p95 (ms) | Cold-Start (ms) | Nodes Visited (avg) | Edges Examined / Cands Eval (avg) | Edges Followed (avg) | Index Mem (MB) | Query Peak Mem (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Engine A (BFS)** | 2.0889 | 2.4895 | 5.3549 | 9,328.29 | 53,756.29 | 53,756.29 | 1.8917 | 1,396.34 |
| **Engine A (DFS)** | 0.5549 | 0.5955 | 5.3549 | 5,592.43 | 10,121.57 | 10,121.57 | 1.8917 | 1,396.34 |
| **Engine B (BFS, Virtual View)** | 0.0115 | 0.0256 | 1.3396 | 37.14 | 39.29 | 39.29 | 20.9643 | 5.80 |
| **Engine C (Best-Synapse Path)** | 0.0043 | 0.0081 | 1.1735 | 5.00 | 12.00 | 4.00 | 20.9643 | 3.74 |

### Medium Dataset (`50,000` nodes, `562,363` synapses)

| Engine | Warm Median (ms) | Warm p95 (ms) | Cold-Start (ms) | Nodes Visited (avg) | Edges Examined / Cands Eval (avg) | Edges Followed (avg) | Index Mem (MB) | Query Peak Mem (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Engine A (BFS)** | 5.9488 | 6.2304 | 25.2675 | 37,953.57 | 99,547.43 | 99,547.43 | 10.5743 | 5,091.16 |
| **Engine A (DFS)** | 1.5939 | 1.9298 | 25.2675 | 17,830.57 | 25,446.29 | 25,446.29 | 10.5743 | 5,091.16 |
| **Engine B (BFS, Virtual View)** | 0.0073 | 0.0207 | 9.8001 | 50.57 | 52.57 | 52.57 | 104.2810 | 5.64 |
| **Engine C (Best-Synapse Path)** | 0.0042 | 0.0082 | 10.3200 | 5.00 | 10.57 | 4.00 | 104.2810 | 3.81 |

### Large Dataset (`100,000` nodes, `1,132,230` synapses)

| Engine | Warm Median (ms) | Warm p95 (ms) | Cold-Start (ms) | Nodes Visited (avg) | Edges Examined / Cands Eval (avg) | Edges Followed (avg) | Index Mem (MB) | Query Peak Mem (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Engine A (BFS)** | 7.2583 | 7.7006 | 45.7963 | 54,628.14 | 100,045.86 | 100,045.86 | 21.1991 | 6,035.85 |
| **Engine A (DFS)** | 2.3739 | 2.8243 | 45.7963 | 27,367.43 | 35,778.86 | 35,778.86 | 21.1991 | 6,035.85 |
| **Engine B (BFS, Virtual View)** | 0.0105 | 0.0276 | 20.7911 | 34.71 | 36.71 | 36.71 | 208.3345 | 5.71 |
| **Engine C (Best-Synapse Path)** | 0.0046 | 0.0082 | 20.2185 | 5.00 | 10.43 | 4.00 | 208.3345 | 3.74 |

> **Important Semantics Distinction**: Engine A and Engine B perform exhaustive depth-bounded subgraph reachability (`max_depth=4`). Engine C performs single-path deterministic best-synapse selection (not exhaustive reachability); its `Candidates Evaluated` (`10.43–12.00`) is reported separately from `Edges Followed` (`4.00`).

---

## 3. Separate Preprocessing & Phase-Level Timing Breakdown

### Upfront Index Construction (Measured Separately)

| Dataset | Engine A Adjacency Build (ms) | Engine A Adjacency Mem (MB) | 67-Repo Full Forward+Reverse Index Build (ms) | 67-Repo Full Index Mem (MB) |
|---|---:|---:|---:|---:|
| **Small (10k)** | 6.80 | 1.89 | 94.78 | 20.96 |
| **Medium (50k)** | 34.40 | 10.57 | 589.51 | 104.28 |
| **Large (100k)** | 69.97 | 21.20 | 1,409.05 | 208.33 |

### Warm Query Phase Breakdown (Median ms across 7 intents)

| Dataset | Engine | Intent Resolution (ms) | Repo Activation (ms) | Graph / View Build (ms) | Candidate Retrieval (ms) | Synapse Selection (ms) | Traversal Loop (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Small** | Engine B | 0.00013 | 0.00040 | 0.00008 | 0.00579 | 0.00000 | 0.01033 |
| **Small** | Engine C | 0.00058 | 0.00067 | 0.00000 | 0.00125 | 0.00104 | 0.00294 |
| **Medium** | Engine B | 0.00013 | 0.00044 | 0.00008 | 0.00340 | 0.00000 | 0.00619 |
| **Medium** | Engine C | 0.00054 | 0.00063 | 0.00000 | 0.00121 | 0.00085 | 0.00290 |
| **Large** | Engine B | 0.00013 | 0.00042 | 0.00008 | 0.00506 | 0.00000 | 0.00910 |
| **Large** | Engine C | 0.00056 | 0.00065 | 0.00000 | 0.00137 | 0.00092 | 0.00325 |

---

## 4. Performance Improvements & Reductions

### Engine B (Intent-Filtered Virtual Graph) vs Engine A (Baseline BFS)

| Dataset | Warm Speedup | Warm Time Reduction (%) | Cold-Start Speedup | Examined Edges Reduction (%) | Query Peak Memory Reduction (%) |
|---|---:|---:|---:|---:|---:|
| **Small** | **180.98x** | **99.45%** | 4.00x | **99.93%** | 99.58% (1,396.34 KB → 5.80 KB) |
| **Medium** | **811.24x** | **99.88%** | 2.58x | **99.95%** | 99.89% (5,091.16 KB → 5.64 KB) |
| **Large** | **691.27x** | **99.86%** | 2.20x | **99.96%** | 99.91% (6,035.85 KB → 5.71 KB) |

### Engine C (Intent-Filtered Best-Synapse Selection) vs Engine A (Baseline BFS)

| Dataset | Warm Speedup | Warm Time Reduction (%) | Cold-Start Speedup | Candidates Reduction (%) | Followed Edges Reduction (%) | Target Coverage (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Small** | **489.09x** | **99.80%** | 4.56x | **99.98%** | **99.99%** | **100.0%** (primary: 100.0%) |
| **Medium** | **1,413.35x** | **99.93%** | 2.45x | **99.99%** | **100.00%** | **100.0%** (primary: 100.0%) |
| **Large** | **1,583.40x** | **99.94%** | 2.27x | **99.99%** | **100.00%** | **100.0%** (primary: 100.0%) |

---

## 5. Correctness Verification

All automated correctness assertions passed (`all_passed = True`) on **Small**, **Medium**, and **Large**:

- **Schema & Mapping Coverage**: `67/67` synapse types verified present across the `15` intent mappings.
- **Node Isolation**: `UniversalNodeRepository` nodes store zero incoming/outgoing edge lists.
- **67 Independent Repositories & Reverse Indexes**: All `67` `SynapseRepository` instances verified for both forward (`source_id`) and reverse (`dest_id`) lookup consistency.
- **Engine A & Engine B Reference Equivalence**:
  - `Engine A` BFS and DFS matched independent reference BFS/DFS on the full graph across all 7 intents and all 3 dataset sizes.
  - `Engine B` BFS and DFS matched independent reference BFS/DFS run on explicitly filtered graphs (`G_filtered`) across all 7 intents and all 3 dataset sizes (`100%` exact node-set and edge-set equality).
- **Engine C Validity & Target Coverage**: All paths stayed within `max_depth = 4`, traversed only intent-allowed synapse types, and achieved `100.0%` target coverage (`7/7` intents hitting both `expected_targets` and `primary_target` on all three scales).

---

## 6. Root-Cause Performance Analysis & Slowdown Cases

### Why Engine B and Engine C Achieve 181x–1,583x Warm Speedups
1. **Exponential Branching Suppression (Primary Driver)**: At `max_depth = 4`, unfiltered traversal (`Engine A`) expands nodes with an average branching factor of ~11.3 across all 67 types, rapidly reaching `9,328` nodes (Small), `37,954` nodes (Medium), and `54,628` nodes (Large), examining up to `100,046` edges. Activating only the `5–7` relevant repositories (`~7.5%–10.4%` of types) reduces the effective branching factor by an order of magnitude, shrinking the reachable subgraph to `34.7–50.6` nodes and `36.7–52.6` edges (`>99.93%` edge reduction).
2. **Zero-Copy Virtual Graph View**: Constructing `VirtualGraphView` takes **`0.00008 ms` (80 ns)** because it only bundles tuple references to pre-indexed repositories without copying nodes or edges.
3. **Engine C Single-Path Pruning**: By replacing queue-based branching with single-pass linear maximum selection over `(relevance, priority, weight)`, Engine C visits only `5` nodes (`4` hops) and evaluates only `10.4–12.0` candidates total, keeping latency nearly constant (`0.0042–0.0046 ms`) regardless of graph size from 10k to 100k nodes.

### Measured Cases Where the Proposed Architecture Is Slower or More Expensive
1. **Shallow 1-Hop Lookup (`max_depth = 1`)**:
   Measured directly on the **Large** dataset (`DEFINITION`, `source_node = 11038`, `max_depth = 1`):
   - **Engine A (BFS)**: `0.000855 ms`
   - **Engine B (BFS)**: `0.001833 ms` (**2.14x slower** than Engine A)
   - **Engine C**: `0.002000 ms` (**2.34x slower** than Engine A)
   - *Cause*: For a single hop, Engine A performs one hash-table lookup (`adj.get(u)`), whereas Engine B/C pay intent resolution, repository activation, virtual view creation, and `5` separate per-repository dictionary lookups (`repo.get_outgoing(u)`). The multi-repo dispatch overhead exceeds the savings of skipping ~10 non-matching edges at depth 1.
2. **Full Upfront Index Construction & Index Memory Footprint**:
   - Building **both** forward and reverse indexes across `67` separate repositories up front takes **`1,409.05 ms`** and **`208.33 MB`** on Large, compared to **`69.97 ms`** and **`21.20 MB`** for Engine A's single forward-only adjacency list (**20.1x** slower upfront build, **9.8x** larger index memory).
   - *Cause*: Partitioning 1.13M edges across `67 × 2 = 134` hash tables creates millions of tiny 1–2 element buckets, whereas a unified forward adjacency list shares one bucket per `source_id`. Note that **on-demand lazy indexing** (indexing only the active 5–7 repositories at cold-start) reverses this for single queries (`20.79 ms` for Engine B vs `45.80 ms` for Engine A on Large).
