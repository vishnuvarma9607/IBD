# IBD — Intent-Based Graph Reduction: Controlled Benchmark Report

> **Date:** 2026-12-26  
> **Experiment Scope:** Pure Graph Reduction & Traversal Evaluation (`ZERO` LLM inference, `ZERO` AI classification, deterministic shared entity resolution)  
> **Systems Compared:** System A (Traditional Complete Graph), System B (IBD Intent-Filtered Virtual Graph), System C (Conventional Flat Adjacency-List Control over System B's Active Graph)

---

## Section A — Experimental Configuration

| Parameter | Configuration / Measured Value |
|---|---|
| **Hardware** | Apple M5 (`arm64`, 10 CPU cores), 16 GB unified memory |
| **OS & Python** | macOS 27.0.1 (`macOS-27.0.1-arm64-arm-64bit`), Python `3.12.14` |
| **Benchmark Script** | `benchmark_intent_graph.py` (uses `time.perf_counter_ns()` and `tracemalloc`) |
| **Warm-up / Measured Repetitions** | `3` warm-up iterations + `10` measured repetitions per query and traversal config |
| **Traversal Parameters** | `max_depth = 3`, `bidirectional = True`, both `BFS` and `DFS` |
| **Real Dataset Snapshot** | Persisted automotive KB: `156` nodes, `87` registered synapse types, `157` synapses (`random_seed=42`) |
| **Real Query Workload** | `45` grounded questions (`EVALUATION_QUESTIONS.json`: `22` single-intent, `23` multi-intent across all 6 automotive domains) |
| **Logical Query Inputs** | Strictly `(query, expected_intents)`; starting node resolved deterministically & identically for A, B, and C via `IBDQueryEngine.resolve_query_nodes(query, entities=None, limit=1)` |
| **Separate Synthetic Scale Workload** | Deterministic scaled graphs (`10,000` nodes / `11,043` synapses and `50,000` nodes / `54,897` synapses; `12` hub queries each, `seed=42`) preserving observed out-degree and synapse-type frequency distributions — reported **strictly separately** from the real dataset |

### Cold Initialization Costs (Measured Separately)

| Cold Operation | Latency (ms) |
|---|---:|
| Load persisted IBD state (`.ibd_state.json`) | `1.2911 ms` |
| Cold index build across all `87` `SynapseRepository` instances (157 synapses) | `0.0213 ms` |
| System A one-time complete-graph adjacency-list build (`include_reverse=True`) | `0.0529 ms` |
| System C one-time complete non-empty repo flat adjacency build | `0.0267 ms` |
| System B cold per-query active repository index build (median across 45 queries) | `0.00746 ms` |

---

## Section B — Complete Versus Reduced Graph

Global graph size distinction: **Complete Graph** (`156` registered nodes, `87` synapse types, `157` synapses) vs. **Globally Eligible Reduced Graph** (`V_active` incident node IDs via forward/reverse repository indexes + `E_active` edges inside activated repositories) vs. **Query-Reachable Graph** (within `max_depth=3`).

### 1. Real Automotive Dataset (`n = 45` Queries)

| Slice | Complete Nodes / Types / Synapses | Active Types (Mean / Med.) | Union Dupes Removed (Mean) | Active Incident Nodes `V_active` (Mean / Med.) | Active Node Reduction (%) | Active Synapses `E_active` (Mean / Med.) | Active Synapse Reduction (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All Queries (`n=45`)** | `156` / `87` / `157` | `17.82` / `21.0` | `0.87` | `53.33` / `53.0` | **`65.81%`** (med. `66.03%`) | `39.33` / `42.0` | **`74.95%`** (med. `73.25%`) |
| **Single-Intent (`n=22`)** | `156` / `87` / `157` | `10.36` / `8.0` | `0.00` | `42.09` / `46.5` | **`73.02%`** (med. `70.20%`) | `31.27` / `34.0` | **`80.08%`** (med. `78.35%`) |
| **Multi-Intent (`n=23`)** | `156` / `87` / `157` | `24.96` / `29.0` | `1.70` | `64.09` / `71.0` | **`58.92%`** (med. `54.49%`) | `47.04` / `51.0` | **`70.04%`** (med. `67.52%`) |

### 2. Per-Domain Active Graph Reductions (Real Dataset)

| Automotive Domain (`n`) | Active Node Reduction (%) | Active Synapse Reduction (%) | Traversed Node Reduction BFS (%) | Examined Synapse Reduction BFS (%) |
|---|---:|---:|---:|---:|
| **Engine and Powertrain (`12`)** | `69.87%` | `79.09%` | `64.65%` | `66.11%` |
| **Cooling and Lubrication (`8`)** | `65.06%` | `73.97%` | `60.97%` | `63.52%` |
| **Braking Systems (`6`)** | `65.39%` | `74.52%` | `51.17%` | `66.03%` |
| **Steering and Suspension (`5`)** | `63.59%` | `72.87%` | `42.22%` | `46.98%` |
| **Electrical Systems (`6`)** | `63.89%` | `72.72%` | `19.55%` | `18.57%` |
| **Electric Vehicle Systems (`8`)** | `63.62%` | `73.01%` | `61.03%` | `64.03%` |

### 3. Separate Synthetic Scaling Datasets (`seed = 42`, Observed Degree & Type Distributions)

| Synthetic Scale | Complete Nodes / Synapses | Active Incident Nodes (Mean) | Active Node Reduction (%) | Active Synapses (Mean) | Active Synapse Reduction (%) | Cold Repo Index Build (ms) | Cold System A Build (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`10,000` Nodes (`12` queries)** | `10,000` / `11,043` | `3,152.17` | **`68.48%`** (med. `64.03%`) | `2,706.92` | **`75.49%`** (med. `72.59%`) | `3.0914 ms` | `1.4878 ms` |
| **`50,000` Nodes (`12` queries)** | `50,000` / `54,897` | `15,934.00` | **`68.13%`** (med. `63.62%`) | `13,539.33` | **`75.34%`** (med. `72.42%`) | `24.4588 ms` | `8.0129 ms` |

---

## Section C — Traversal Comparison (Systems A, B, and C for BFS & DFS)

### 1. Real Automotive Dataset (`n = 45` Queries, Median & P95 Latencies in ms)

| Metric | System A (Complete Graph) | System B (IBD Virtual Graph) | System C (Flat Adj Control) |
|---|---:|---:|---:|
| **BFS Traversal-Only Median / P95** | `0.00206` / `0.00504` | `0.00671` / `0.01738` | **`0.00100`** / **`0.00187`** |
| **DFS Traversal-Only Median / P95** | `0.00206` / `0.00575` | `0.00667` / `0.01792` | **`0.00100`** / **`0.00229`** |
| **Traversal Speedup vs A (BFS / DFS)** | `1.00x` | `0.3070x` / `0.3088x` *(slower)* | **`2.0600x` / `2.0600x`** *(faster)* |
| **BFS Complete Operation Median** | **`0.35644 ms`** | `0.36452 ms` (`0.9778x`) | `0.36150 ms` (`0.9860x`) |
| **DFS Complete Operation Median** | **`0.35654 ms`** | `0.36467 ms` (`0.9777x`) | `0.36156 ms` (`0.9861x`) |

*Note on Real Dataset Complete Operation Time:* Deterministic entity resolution (`resolve_query_nodes`) took **`0.35310 ms`** median (`96.9%` of total execution time for all three systems). Isolating non-resolution graph overhead for System B: `intent_map_retrieval = 0.00033 ms`, `set_union = 0.00281 ms`, `repo_activation = 0.00075 ms`, `virtual_graph_construction = 0.00306 ms` (`0.00695 ms` total vs System C `0.00496 ms` flat build).

### 2. Separate Synthetic Scaling Results (`10k` and `50k` Nodes)

| Scale | Metric | System A | System B | System C (Control) | Speedup A/B | Speedup A/C |
|---|---|---:|---:|---:|---:|---:|
| **`10k` Nodes** (`11,043e`) | BFS Trav Median / P95 (ms) | `0.09460` / `0.18396` | **`0.01884`** / `0.07212` | **`0.00254`** / `0.00825` | **`5.0212x`** | **`37.2441x`** |
| **`10k` Nodes** | DFS Trav Median / P95 (ms) | `0.08216` / `0.10308` | **`0.01961`** / `0.06929` | **`0.00279`** / `0.00900` | **`4.1897x`** | **`29.4480x`** |
| **`10k` Nodes** | BFS / DFS Complete Op (ms) | `0.09473` / `0.08226` | **`0.08851`** / `0.08947` | `0.51184` / `0.51207` | **`1.0703x`** / `0.9194x` | `0.1851x` / `0.1606x` |
| **`50k` Nodes** (`54,897e`) | BFS Trav Median / P95 (ms) | `0.11246` / `0.14783` | **`0.03003`** / `0.09617` | **`0.00546`** / `0.01225` | **`3.7449x`** | **`20.5971x`** |
| **`50k` Nodes** | DFS Trav Median / P95 (ms) | `0.10680` / `0.15442` | **`0.03191`** / `0.10558` | **`0.00591`** / `0.01146` | **`3.3469x`** | **`18.0711x`** |
| **`50k` Nodes** | BFS / DFS Complete Op (ms) | **`0.11258`** / **`0.10694`** | `0.67499` / `0.67511` | `3.41814` / `3.41934` | `0.1668x` / `0.1584x` | `0.0329x` / `0.0313x` |

**Key Scaling Finding:** At `10k` and `50k` nodes, System B's virtual traversal becomes **`5.02x`** and **`3.74x` faster** than System A, and System C is **`37.24x` / `20.60x` faster**. However, at `50k` nodes, *eagerly* computing the global `V_active` incident node set across `~13,539` active edges per query (`b_graph_construction_ms = 0.5973 ms`) or rebuilding System C's flat adjacency list per query (`c_build_ms = 3.4032 ms`) costs more than System A's `0.1125 ms` traversal! Avoiding global incident-set scans during pure query execution keeps System B's construction cost $O(|\text{repos}|)$ (`~0.003 ms`).

---

## Section D — Nodes Visited

| Dataset & Slice | System A BFS Nodes (Mean) | System B BFS Nodes (Mean) | System C BFS Nodes (Mean) | BFS Traversed Node Reduction (%) | System A DFS Nodes (Mean) | System B/C DFS Nodes (Mean) | DFS Traversed Node Reduction (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Real All (`n=45`)** | `15.80` | `4.71` | `4.71` | **`53.05%`** (med. `63.64%`) | `15.56` | `4.71` | **`52.89%`** |
| **Real Single-Intent (`n=22`)** | `17.05` | `4.27` | `4.27` | **`50.16%`** (med. `62.61%`) | `16.59` | `4.27` | **`49.99%`** |
| **Real Multi-Intent (`n=23`)** | `14.61` | `5.13` | `5.13` | **`55.82%`** (med. `63.64%`) | `14.57` | `5.13` | **`55.66%`** |
| **Synthetic `10k` (`n=12`)** | `1,106.42` | `31.25` | `31.25` | **`97.32%`** (med. `98.37%`) | `886.67` | `31.25` | **`96.65%`** |
| **Synthetic `50k` (`n=12`)** | `1,347.08` | `43.67` | `43.67` | **`96.83%`** (med. `96.48%`) | `1,254.25` | `42.42` | **`96.70%`** |

---

## Section E — Synapses Examined

Examined edges count every candidate loop inspection during BFS/DFS; unique reachable edges count distinct `synapse_id`s touched (`3.73` mean vs `7.07` examined on Real `45`).

| Dataset & Slice | System A BFS Examined | System B/C BFS Examined | BFS Unique Reachable Edges | BFS Examined Synapse Reduction (%) | System A DFS Examined | System B/C DFS Examined | DFS Examined Synapse Reduction (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Real All (`n=45`)** | `27.53` | `7.07` | `3.73` | **`56.81%`** (med. `69.23%`) | `26.91` | `7.07` | **`56.64%`** |
| **Real Single-Intent (`n=22`)** | `29.91` | `6.36` | `3.32` | **`52.97%`** (med. `67.55%`) | `29.14` | `6.36` | **`52.95%`** |
| **Real Multi-Intent (`n=23`)** | `25.26` | `7.74` | `4.13` | **`60.48%`** (med. `69.23%`) | `24.78` | `7.74` | **`60.17%`** |
| **Synthetic `10k` (`n=12`)** | `1,495.83` | `44.92` | `30.67` | **`97.12%`** (med. `98.09%`) | `1,166.50` | `44.92` | **`96.31%`** |
| **Synthetic `50k` (`n=12`)** | `1,592.75` | `60.75` | `42.75` | **`96.27%`** (med. `95.94%`) | `1,481.33` | `59.33` | **`96.10%`** |

---

## Section F — Time Complexity

### Theoretical Complexity
- **System A (Traditional BFS/DFS):** $O(V_r + E_r)$, where $V_r, E_r$ are reachable vertices and examined edges in the complete graph within `max_depth`.
- **System B (Intent-Filtered Virtual BFS/DFS):**
  - **Pre-traversal Intent Overhead:**
    - Intent map retrieval: $O(|I_{\text{query}}|)$ (`0.00033 ms` median real)
    - Set union deduplication: $O(\sum_{i} |S(I_i)|)$ (`0.00281 ms` median real)
    - Warm repository activation: $O(|S_{\text{active}}|)$ (`0.00075 ms` median real)
    - Virtual view creation: $O(1)$ zero-copy reference if incident node set is omitted, or $O(|V_{\text{active}}|)$ when computing global `V_active` from repository hash keys (`0.00306 ms` real; `0.0617 ms` at `10k`; `0.5973 ms` at `50k`).
  - **Traversal:** $O(|S_{\text{active}}| \cdot V_{r,I} + E_{r,I})$ because each popped vertex checks $|S_{\text{active}}|$ active repository hash maps (giving System B an extra $|S_{\text{active}}|$ dispatch factor vs System C's $O(V_{r,I} + E_{r,I})$ flat adjacency lookup).
- **System C (Flat Adjacency Control):** Per-query construction is $O(E_{\text{active}})$ (`0.00496 ms` real; `0.5054 ms` at `10k`; `3.4032 ms` at `50k`); traversal is $O(V_{r,I} + E_{r,I})$.

Intent filtering **does not change worst-case BFS/DFS asymptotic complexity**, because both still scale linearly in reachable vertices and examined edges. Instead, measured improvements come from shrinking $(V_{r,I}, E_{r,I}) \ll (V_r, E_r)$ (`53%–97%` search-space reduction). When $E_r$ is tiny (`27.5` edges on Real `156`), the $|S_{\text{active}}|$ dispatch constant makes B `3.26x` slower than A (`0.00671 ms` vs `0.00206 ms`); once $E_r$ grows into thousands (`10k`/`50k` scale), pruning `>96%` of edges overcomes dispatch overhead (`3.74x–5.02x` speedup).

---

## Section G — Memory Consumption

Measured via `tracemalloc` peak allocations (median KB):

| Dataset | System A Traversal (KB) | System B Active View Construct (KB) | System B BFS Traversal (KB) | System C Flat Adj Build (KB) | System C BFS Traversal (KB) |
|---|---:|---:|---:|---:|---:|
| **Real All (`45`)** | `2.93 KB` | `4.80 KB` | `2.65 KB` | `9.84 KB` | **`1.79 KB`** |
| **Real Single (`22`)** | `2.93 KB` | `4.80 KB` | `2.65 KB` | `7.96 KB` | **`1.79 KB`** |
| **Real Multi (`23`)** | `2.86 KB` | `6.80 KB` | `3.16 KB` | `12.41 KB` | **`2.29 KB`** |
| **Synthetic `10k`** | `101.77 KB` | `256.80 KB` | `4.35 KB` | `585.20 KB` | **`4.10 KB`** |
| **Synthetic `50k`** | `239.35 KB` | `1,536.80 KB` | **`6.39 KB`** | `3,210.88 KB` | `8.29 KB` |

During pure traversal at `10k`/`50k` nodes, reduced graphs allocate **`4.35–8.29 KB`** vs **`101.77–239.35 KB`** in System A (up to **`97.3%`** less traversal working memory). Constructing System C's flat copy allocates roughly **`2x`** the memory of System B's virtual view (`3,210.9 KB` vs `1,536.8 KB` at `50k`).

---

## Section H — Correctness & Data Integrity

- **SHA-256 Snapshot Parity (`state_unchanged_by_queries: True`):**
  - `.ibd_state.json`: `1c40aca6b0f1efce8d4544fee2f6ff1d4ad7c783b7be36738cea727a5279f170` (identical pre/post)
  - `.ibd_synapse_memory.json`: `33293a56c1f5b679ba59b8f2694f3620bfb910194de0503942eb0f679186fd15` (identical pre/post)
  - `.ibd_intent_synapse_map.json`: `fba67bd31b61b6839cb2c5313d54d4214df4e56d0c3cb3dd9892d2a9df85dd3f` (identical pre/post)
- **Exact Algorithmic Parity (`all_correctness_passed: True`):** Across **all `45` real queries** and **all `24` synthetic scaling queries** (`10k` and `50k`), System B passed all 9 checks: zero invalid node/synapse references, zero inactive synapse types traversed, exact active graph match with System C, **100% identical BFS/DFS visited-node sets and traversed-edge sets between System B, System C, and an independent materialized reference BFS/DFS**.

---

## Section I — Failure Cases (Recall / Mapping Incomplete Reachability)

Auditing System B's reachable ground-truth outputs against System A (`max_depth=3`) on all `45` real queries exposed **`7` intent-incomplete queries (`15.56%`; `2/22` single-intent, `5/23` multi-intent)** where strict intent filtering excluded required knowledge present in the complete graph:

1. **Missing Direct Intent-to-Synapse Mappings (`4` queries):**
   - `Q03` (`FUNCTION`, anchor `Crankshaft`): requires `transfers_to` (`Crankshaft → Transmission`), which is mapped only to `RELATIONSHIP` — misses `Transmission`.
   - `Q11` (`PROCESS|CAUSE`, anchor `Air-Fuel Mixture`): requires dynamic synapse `compresses` (`Pistons → Air-Fuel Mixture`), mapped only to `FUNCTION` — misses `Pistons`.
   - `Q28` (`FUNCTION|IDENTIFICATION`, anchor `Steering Wheel`): requires `contributes_to` (not mapped to `FUNCTION|IDENTIFICATION`) — misses `Electric Power Steering Motor`, `Steering Column`.
   - `Q30` (`FUNCTION|EFFECT`, anchor `Shock Absorber`): requires `supports` (mapped to `RELATIONSHIP`) — misses `Coil Spring`, `Sway Bar`, `Vehicle Curb Weight`, `Body Roll`.
2. **Pruned Multi-Hop Compositional / Structural Bridges (`3` queries):**
   - `Q08` (`PROCESS`, anchor `four-stroke spark-ignition engine`): all 4 stage facts exist under `consists_of` (`COMPOSITION`), which `PROCESS` alone excludes (`intake/compression/power/exhaust stage` missed).
   - `Q17` (`QUANTITY|FUNCTION`, anchor `Engine Coolant`): System A traverses an intermediate structural bridge to reach `Thermostat` and `Coolant Flow`, which System B prunes.
   - `Q18` (`FUNCTION|EFFECT`, anchor `Water Pump`): intermediate bridge edges to `Cooling Fan` and `Airflow across Radiator` fall outside `FUNCTION|EFFECT`.

*(No mappings were edited or patched to mask these failures.)*

---

## Section J — Final Conclusion

| Evaluation Criterion | Does Intent-Based Reduction Improve It? | Measured Summary |
|---|---|---|
| **Global Active Graph Size** | **Yes (Strongly)** | Real: **`-65.81%`** active nodes, **`-74.95%`** active synapses. Synthetic `10k`/`50k`: **`-68.1%` to `-68.5%`** nodes, **`-75.3%` to `-75.5%`** synapses. |
| **Nodes Actually Visited** | **Yes (Strongly)** | Real: **`-53.05%`** BFS / **`-52.89%`** DFS (`15.80 → 4.71`). Synthetic `10k`/`50k`: **`-96.8%` to `-97.3%`**. |
| **Synapses Examined** | **Yes (Strongly)** | Real: **`-56.81%`** BFS / **`-56.64%`** DFS (`27.53 → 7.07`). Synthetic `10k`/`50k`: **`-96.1%` to `-97.1%`**. |
| **Traversal-Only Latency** | **Conditional (Yes at Scale; No in B on tiny graphs)** | On `156` nodes, flat control **C (`0.00100 ms`) beats A (`0.00206 ms`) by `2.06x`**, while virtual dispatch **B (`0.00671 ms`) is slower than A (`0.307x`)**. Once scaled (`10k`/`50k`), **B beats A by `5.02x` / `3.74x` BFS (`4.19x` / `3.35x` DFS)** and **C beats A by `37.24x` / `20.60x`**. |
| **Total End-to-End Retrieval Latency** | **No on Small Graph or When Rebuilding Indexes per Query** | Real E2E is dominated by shared `resolve_query_nodes` (`0.353 ms`), making A (`0.356 ms`), C (`0.362 ms`), and B (`0.365 ms`) virtually tied (`0.978x`). At `50k` nodes, eager global incident-node collection (`0.597 ms` in B) or per-query adjacency materialization (`3.403 ms` in C) outweighs traversal savings (`0.167x` / `0.033x`), whereas avoiding full-repo key scans keeps virtual construction $O(|\text{repos}|)$. |
| **Completeness Risk** | **Tradeoff Observed** | Strict intent pruning achieved `100%` subgraph parity with materialized controls, but omitted required facts on **`7/45` (`15.56%`)** real queries due to single-intent exclusions or structural bridge pruning. |
