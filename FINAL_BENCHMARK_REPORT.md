# IBD — Final Comprehensive Benchmark & Comparative Evaluation Report

> **Evaluation Date:** 2026-12-26  
> **Project:** IBD (Intent-Based Dynamic Graph Architecture)  
> **Dataset Scope:** Grounded Automotive Engineering Knowledge Base (156 Nodes, 87 Synapse Types, 157 Synapses, 45 Grounded QA Items)  
> **Preservation Guarantee:** Zero mutations to `.ibd_state.json`, `.ibd_synapse_memory.json`, `.ibd_intent_synapse_map.json`, source code, `LICENSE`, or prior benchmark artifacts (`BENCHMARK_REPORT.md`, `benchmark_results.*`, `intent_graph_benchmark.json`).

---

## A. Hardware and Model Configuration

| Component | Measured Configuration |
|---|---|
| **Machine / Processor** | Apple M5 (`arm64`, 10 CPU cores) |
| **Unified Memory** | 16 GB |
| **Operating System** | macOS 27.0.1 (`macOS-27.0.1-arm64-arm-64bit`) |
| **Python Environment** | Python 3.12.14 (`/Users/vishnuvarma/qwen-env/bin/python`) |
| **Inference Runtime** | MLX `0.32.2`, `mlx_lm` `0.31.3`, Device: `Device(gpu, 0)` |
| **Local AI Model** | `mlx-community/Qwen2.5-3B-Instruct-4bit` (4-bit quantized) |
| **Decoding Settings** | Identical across Standard LLM, BM25 RAG, and IBD + LLM (`temp=0.0`, `max_tokens=160` for QA) |
| **Cold State Load Time** | `1.986 ms` |
| **Cold Model Load Time** | `572.452 ms` |
| **Process RSS (Before → After Model)** | `99.91 MB` → `1,136.94 MB` (`+1,037.03 MB` model memory delta) |
| **Engine A Adjacency Build Time** | `0.0475 ms` |
| **BM25 Index Build Time** | `0.4323 ms` (`93` chunks) |

---

## B. Automotive Dataset Description

All experiments evaluated the live persisted IBD automotive knowledge snapshot (`seed=42`, verified unchanged pre/post evaluation via SHA-256).

### Knowledge Base Snapshot

- **Universal Nodes:** `156` (zero duplicate entities)
- **Registered Synapse Types:** `87` (`67` initial vocabulary + `20` dynamically registered automotive relationship types; `87` independently indexed forward/reverse synapse repositories)
- **Total Stored Synapses:** `157` (zero duplicates; zero dangling node references)
- **Supporting Document Chunks (RAG Corpus):** `93` sentence/triple-level chunks with exact original source attribution

| Source Document | Stored Synapses |
|---|---:|
| `SAE_Automotive_Systems_Manual.md` | 73 |
| `Bosch_Chassis_and_Electrical_Guide.txt` | 35 |
| `ISO_26262_EV_Powertrain_Handbook.json` | 28 |
| `Four_Stroke_Spark_Ignition_Engine` | 21 |
| **Total** | **157** |

### Evaluation Question & Ground-Truth Set (`EVALUATION_QUESTIONS.json` / `GROUND_TRUTH_ANSWERS.json`)

- **Total Questions:** `45` (strictly answerable from stored facts; `22` single-intent, `23` multi-intent; random seed `42`)
- **Domain Coverage:**
  - Engine and Powertrain: `12`
  - Cooling and Lubrication: `8`
  - Electric Vehicle Systems: `8`
  - Braking Systems: `6`
  - Electrical Systems: `6`
  - Steering and Suspension: `5`
- **Intent Coverage (`13` supported intents across the `15` foundational categories):** `FUNCTION` (16), `COMPOSITION` (9), `RELATIONSHIP` (9), `PROCESS` (8), `CAUSE` (7), `QUANTITY` (6), `LOCATION` (4), `IDENTIFICATION` (4), `EFFECT` (3), `PURPOSE` (2), `DEFINITION` (1), `CLASSIFICATION` (1), `COMPARISON` (1). (`DESCRIPTION` and `PROCEDURE` standalone ground-truth items were not forced without distinct unsupported facts.)

---

## C. Experiment A — Graph Traversal Comparison

All three exhaustive traversal comparisons operated on identical starting anchors, `max_depth=3`, `bidirectional=True`, with `2` warm-up runs and `5` measured repetitions per query (`45` queries). **Engine C** (single-path greedy best-synapse selection) is reported separately because it does not preserve exhaustive reachability.

### Exhaustive Traversal Systems Compared

| Metric (45 Queries) | A1: Traditional Full-Graph (Complete Graph) | A2: IBD Intent-Filtered Dynamic Graph (Virtual View) | A3: Conventional Adjacency-List Control (Same Active Subgraph as A2) |
|---|---:|---:|---:|
| **Mean Active Synapse Types** | `87.00` (all) | `26.84` (median `30`) | `26.84` (same as A2) |
| **Mean Active Synapses** | `157.00` (all) | `58.67` (median `58`) | `58.67` (same as A2) |
| **Mean Nodes Visited (BFS)** | `17.04` (median `15`) | `6.33` (median `5`) | `6.33` (exact parity) |
| **Mean Synapses Examined (BFS)** | `29.82` (median `27`) | `10.22` (median `8`) | `10.22` (exact parity) |
| **Mean Synapses Examined (DFS)** | `29.24` (median `27`) | `10.16` (median `8`) | `10.16` (exact parity) |
| **Mean BFS Synapse Reduction** | — (baseline) | **`51.78%`** (median `55.10%`, p95 `97.33%`) | `51.78%` |
| **Mean DFS Synapse Reduction** | — (baseline) | **`51.42%`** | `51.42%` |
| **Median BFS Traversal-Only Latency** | `0.00467 ms` (p95 `0.01004 ms`) | `0.02038 ms` (p95 `0.04921 ms`) | **`0.00196 ms`** (p95 `0.00350 ms`) |
| **Median DFS Traversal-Only Latency** | `0.00533 ms` (p95 `0.01046 ms`) | `0.02067 ms` (p95 `0.05075 ms`) | **`0.00221 ms`** (p95 `0.00442 ms`) |
| **Median End-to-End Query Latency (BFS)** | `0.00467 ms` (no LLM cls) | `915.99 ms` (p95 `1,368.61 ms`) | `0.01908 ms` build + `0.00196 ms` trav |
| **Median Additional Memory (`tracemalloc`)** | `2.93 KB` | `3.20 KB` | **`1.95 KB`** |

### A2 Stage-by-Stage Latency Breakdown (Median / Mean / P95 across 45 Queries)

| Stage | Median (ms) | Mean (ms) | P95 (ms) | Share of E2E |
|---|---:|---:|---:|---:|
| **Intent Classification (Local Qwen 2.5-3B MLX)** | `914.903` | `971.295` | `1,367.501` | `99.89%` |
| **Node Retrieval (`UniversalNodeRepository`)** | `1.005` | `0.976` | `1.154` | `0.11%` |
| **Set Union (`IntentSynapseMap`)** | `0.038` | `0.040` | `0.059` | `< 0.01%` |
| **Virtual Graph Construction** | `0.009` | `0.009` | `0.014` | `< 0.01%` |
| **Synapse Set Retrieval** | `0.006` | `0.006` | `0.009` | `< 0.01%` |
| **BFS Traversal (A2)** | `0.020` | `0.023` | `0.049` | `< 0.01%` |
| **Total A2 End-to-End (`BFS`)** | **`915.985`** | **`972.349`** | **`1,368.612`** | `100.0%` |

### Derived Speedups & Control Analysis

- **A3 Control vs A1 Baseline (Algorithmic Pruning Benefit Isolated):**
  - BFS traversal speedup (`A1 / A3`): **`2.3827x`** (`0.00467 ms / 0.00196 ms`).
  - DFS traversal speedup (`A1 / A3`): **`2.4118x`** (`0.00533 ms / 0.00221 ms`).
  - This confirms that intent-filtered edge pruning (`51.78%` fewer synapses examined) genuinely accelerates pure graph traversal when executed on a compact flat adjacency list.
- **A2 Virtual View vs A1 Baseline & A3 Control (Dispatch Overhead Exposed):**
  - Traversal-only `A1 / A2` ratio: **`0.2291x`** BFS (`4.36x` slower than A1), **`0.2579x`** DFS (`3.88x` slower than A1).
  - Virtual-view overhead `A2 / A3`: **`10.40x`** slower BFS traversal (`0.02038 ms` vs `0.00196 ms`), because `156`-node subgraphs are too small to amortize dynamically looping across `26–30` separate `SynapseRepository` forward/reverse dictionaries (`mean 2.5–29.8` edges total). *(Note: On the preserved synthetic `10k–100k` multi-hop benchmark in `BENCHMARK_REPORT.md`, where pruning eliminates `>99.9%` of edges in dense hubs, virtual filtering outpaces A1 by `181x–811x`. At small scale, materializing A3's compact adjacency list beats A2 by `10x`.)*
- **End-to-End `A1 / A2` Speedup:** **`0.000005x`** (`915.99 ms` vs `0.00467 ms`), dominated (`99.89%`) by local MLX intent-classification inference.
- **Single-Intent (`n=22`) vs Multi-Intent (`n=23`) Traversal Work:**
  - Single-intent activated `23.86` synapse types (mean), reducing BFS edges by `45.99%` (`33.05 → 10.86`, median `39.47%`); E2E median `855.46 ms`.
  - Multi-intent activated `29.70` synapse types (mean), reducing BFS edges by `57.31%` (`26.74 → 9.61`, median `72.00%`); E2E median `978.88 ms`.
- **Engine C — Greedy Best-Synapse Selection (Measured Separately):**
  - Median traversal latency: `0.00575 ms` (mean `0.00600 ms`, p95 `0.01021 ms`).
  - Mean candidates evaluated: `2.53` (median `2.0`); mean edges actually followed: `1.13` (median `1.0`); mean nodes visited: `2.13` (median `2.0`).

---

## D. Experiment B — Three LLM Systems Comparison

All three systems executed identically on `mlx-community/Qwen2.5-3B-Instruct-4bit` (`temp=0.0`, `max_tokens=160`) across all `45` automotive evaluation questions.

| Metric (n=45) | System A: Standard LLM | System B: Conventional RAG (BM25 Top-4) | System C: IBD + LLM | Winner |
|---|---:|---:|---:|---|
| **Accuracy (Rubric Mean)** | `43.33%` | **`88.89%`** | `73.33%` | **Conventional RAG (BM25)** |
| **Strict Accuracy (`score = 1.0`)** | `33.33%` (`15/45`) | **`84.44%`** (`38/45`) | `66.67%` (`30/45`) | **Conventional RAG (BM25)** |
| **Completeness** | `49.95%` | **`90.15%`** | `76.11%` | **Conventional RAG (BM25)** |
| **Groundedness** | `0.00%` | `72.13%` | **`89.10%`** | **IBD + LLM** |
| **Retrieval Precision** | `0.00%` | `60.56%` | **`87.90%`** | **IBD + LLM** |
| **Retrieval Recall** | `0.00%` | **`90.52%`** | `73.89%` | **Conventional RAG (BM25)** |
| **Citation Accuracy** | `0.00%` | **`100.00%`** | `91.11%` | **Conventional RAG (BM25)** |
| **Median Input Tokens (QA Call)** | **`65`** | `220` | `257` *(E2E: 299 w/ cls)* | **Standard LLM** |
| **Median Output Tokens (QA Call)** | `59` | `45` | **`44`** | **IBD + LLM** (concise) |
| **Median Retrieval Latency** | `0.000 ms` | **`0.141 ms`** | `916.034 ms` | **Standard / BM25** |
| **Median Generation Latency** | `1,218.45 ms` | **`1,010.19 ms`** | `1,091.18 ms` | **Conventional RAG (BM25)** |
| **Median End-to-End Latency** | `1,218.45 ms` | **`1,010.32 ms`** | `2,013.01 ms` | **Conventional RAG (BM25)** |
| **P95 End-to-End Latency** | `2,400.12 ms` | **`2,035.31 ms`** | `3,696.72 ms` | **Conventional RAG (BM25)** |

### Domain-Level & Intent-Complexity Breakdown (`LLM_COMPARISON_RESULTS.csv` / `FINAL_BENCHMARK_RESULTS.csv`)

| Slice | Count | SA Accuracy | RAG Accuracy | IBD Accuracy | RAG Groundedness | IBD Groundedness | Mean BFS Edge Red. | Intent Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Engine and Powertrain** | 12 | `66.67%` | **`91.67%`** | `75.00%` | `80.55%` | **`83.33%`** | `66.04%` | `9/12` |
| **Cooling and Lubrication** | 8 | `50.00%` | **`87.50%`** | `62.50%` | `76.04%` | **`96.67%`** | `59.02%` | `8/8` |
| **Braking Systems** | 6 | `33.33%` | **`100.00%`** | `66.67%` | `80.55%` | **`84.03%`** | `55.51%` | `5/6` |
| **Steering and Suspension** | 5 | `10.00%` | **`80.00%`** | `60.00%` | `71.67%` | **`86.67%`** | `34.29%` | `5/5` |
| **Electrical Systems** | 6 | `41.67%` | `75.00%` | **`91.67%`** | `72.71%` | **`95.83%`** | `22.14%` | `6/6` |
| **Electric Vehicle Systems** | 8 | `31.25%` | **`93.75%`** | `81.25%` | `49.11%` | **`90.48%`** | `53.49%` | `7/8` |
| **Single-Intent Queries** | 22 | `47.73%` | **`97.73%`** | `84.09%` | `70.98%` | **`88.20%`** | `45.99%` | — |
| **Multi-Intent Queries** | 23 | `39.13%` | **`80.43%`** | `63.04%` | `73.22%` | **`89.96%`** | `57.31%` | — |

**Key Tradeoff Observed:**
- **IBD + LLM** led on **Retrieval Precision (`87.90%` vs `60.56%`)** and **Groundedness (`89.10%` vs `72.13%`)**, outperforming BM25 RAG on `Electrical Systems` (`91.67%` vs `75.00%`) — notably `Q33` (`Alternator` specs: IBD `1.0` vs RAG `0.0`) and `Q36` (`ECU sensors & CAN bus`: IBD `1.0` vs RAG `0.5`).
- **Conventional BM25 RAG** won on **Accuracy (`88.89%` vs `73.33%`)**, **Completeness (`90.15%` vs `76.11%`)**, **Retrieval Recall (`90.52%` vs `73.89%`)**, **Citation Accuracy (`100.00%` vs `91.11%`)**, and **Latency (`1,010.32 ms` vs `2,013.01 ms`)** because top-4 lexical matching retrieves quantitative values (`800 to 6500 rpm`, `80 to 120 bar`, `2.5 to 5.0 bar`) and sibling component paragraphs without depending on intent-gate accuracy or multi-hop bridge survival.

---

## E. Experiment C — Knowledge Ingestion Quality

Evaluated in an isolated sandbox copy of the persisted `156`-node / `87`-type repository against `10` held-out gold automotive sentences, `3` synonym-reuse stress cases, `3` entity-alias duplicate checks, and `2` genuinely unseen relationship types (`INGESTION_QUALITY_RESULTS.json`).

| Ingestion Metric | Measured Result | Notes |
|---|---:|---|
| **Entity Extraction Precision** | `0.9524` (`95.24%`) | Held-out 10 sentences |
| **Entity Extraction Recall** | `0.9524` (`95.24%`) | Held-out 10 sentences |
| **Relationship Extraction Precision** | `1.0000` (`100.00%`) | Held-out 10 sentences |
| **Relationship Extraction Recall** | `0.9000` (`90.00%`) | `9/10` extracted cleanly |
| **Synapse Classification Accuracy** | `0.9000` (`90.00%`) | `9/10` exact synapse type |
| **Relationship Direction Accuracy** | `0.9000` (`90.00%`) | `9/10` correct source → dest |
| **Provenance Accuracy** | `0.9000` (`90.00%`) | Source filename & evidence preserved |
| **Duplicate Node Detection** | `1.0000` (`100.00%`, `3/3`) | `"EV Battery"`, `"BMS"`, `"PMSM"` resolved to canonical nodes |
| **Duplicate Synapse Reuse Accuracy** | **`0.3333` (`33.33%`, `1/3`)** | Spurious type created (`no_spurious_types_created: false`) |
| **New Relationship Registration Accuracy** | **`0.5000` (`50.00%`, `1/2`)** | `"atomizes"` succeeded; `"rectifies"` lemmatized to `"rectify"` |
| **New Synapse Memory Retrieval Accuracy** | **`0.5000` (`50.00%`, `1/2`)** | `"atomizes"` retrieved via `mem.exists/search` |
| **New Intent Association Accuracy** | **`0.5000` (`50.00%`, `1/2`)** | `"atomizes"` → `["FUNCTION"]`, `validated`, synced to map |

### Ingestion Diagnostic Details
1. **Synonym-Reuse Failure (`1/3`):** On `"Clutch Slip is triggered by Oil Contamination."`, `caused_by` was reused correctly (`1/3`). On `"EV Battery is mounted inside Underbody Chassis Floor."`, the AI proposed a new spurious synapse `mount_inside` instead of reusing `located_in`. On `"Differential Assembly is composed of Ring Gear."`, the AI reused `has_part` instead of the expected `consists_of` inverse/sibling.
2. **New Type Lemmatization Mismatch (`1/2`):** `"Fuel Injector atomizes Liquid Fuel."` registered `atomizes`, added it to `SynapseMemory`, validated it, and mapped it to `["FUNCTION"]` in `IntentSynapseMap`. `"Rectifier Bridge rectifies Alternating Current."` registered the base verb form `rectify` instead of `rectifies`, failing the exact-name lookup (`"rectifies"`).

---

## F. Experiment D — Answer Quality & Structured Rubric Analysis

- **Classification Alignment (`IntentClassifier`):** `40 / 45` (`88.89%`) exact primary/expected intent coverage.
- **Root Causes Where IBD Lost to BM25 RAG (and Both Failed):**
  1. **Intent-Gate Filtering Dropped Required Predicates (`4` zero-score queries; `3` direct losses vs RAG + `1` mutual miss):**
     - `Q06` (`What RPM range does ICE operate at?`): expected `QUANTITY`, classified `DEFINITION` → `operates_at` / `has_value` pruned → `recall=0.0`, `acc=0.0` (RAG `1.0`).
     - `Q17` (`Engine Coolant temp + regulation`): classified `FUNCTION|CLASSIFICATION`, missed `QUANTITY` → `acc=0.0` (RAG also `0.0`).
     - `Q20` (`Engine Oil lubrication + pressure`): classified `FUNCTION|DESCRIPTION`, missed `QUANTITY` → `2.5 to 5.0 bar` pruned (`IBD acc=0.0`, RAG `1.0`).
     - `Q26` (`Hydraulic Braking pressure range`): classified `FUNCTION|DESCRIPTION`, missed `QUANTITY` → `acc=0.0` (RAG `1.0`).
  2. **Multi-Hop Structural Bridge & Sibling Anchor Pruning (`3` zero-score losses vs RAG):**
     - `Q12` (`Transmission → Drive Wheels torque flow`): classified `PROCESS|FUNCTION`, pruned `RELATIONSHIP` edge `connected_to` (`Transmission → Differential`) → `0` facts retrieved (`IBD acc=0.0`, RAG `0.5`).
     - `Q42` (`Hydraulic vs Regenerative Braking`): classified `COMPARISON|FUNCTION|DESCRIPTION`, pruned `consists_of` (`Hydraulic Braking System → Brake Pads`) → `recall=0.0`, `acc=0.0` (RAG `0.5`).
     - `Q28` (`Steering Column assist + Steering Wheel sensor`): resolved single anchor or pruned sibling node relation → `0` facts retrieved (`IBD acc=0.0`, RAG `1.0`).
  3. **Partial Retrieval / Verbosity Cutoff (`4` partial vs full RAG):** `Q10` (`0.5` vs `1.0`), `Q23` (`0.5` vs `1.0`), `Q25` (`0.5` vs `1.0`), `Q35` (`0.5` vs `1.0`), and `Q43` (`recall=1.0` retrieved both facts, but `Qwen2.5-3B` omitted `On-Board Charger` in its concise `0.5`-scored reply).
  4. **Multi-Component Lexical Gap (Both Systems `0.0`):** `Q30` (`Coil Spring`, `Shock Absorber`, `Sway Bar` functions) scored `0.0` on all three systems.

---

## G. Experiment E — Input-Token Consumption & Synapse Memory Savings

Measured using the exact `Qwen2.5-3B-Instruct-4bit` tokenizer (`TOKEN_COMPARISON_RESULTS.csv` & `synapse_memory_token_probes`).

### 1. Decision-Step & Ingestion Probe Token Savings (`SynapseMemory` vs Full `87`-Type Prompt)

| Probe Predicate | Action | Resolved Synapse | Candidates Retrieved | Full-Vocab Baseline Tokens | Decision-Step Tokens | 2-Step Total Tokens | Decision-Step Token Reduction | 2-Step Token Reduction | Total Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `"is mounted inside"` | `propose` | `mount_inside` | 1 | `456` | `206` | `298` | **`54.82%`** | `34.65%` | `1,503.71` |
| `"is triggered by"` | `reuse` | `caused_by` | 4 | `458` | `217` | `309` | **`52.62%`** | `32.53%` | `2,912.32` |
| `"is composed of"` | `reuse` | `has_part` | 3 | `457` | `214` | `306` | **`53.17%`** | `33.04%` | `1,695.49` |
| `"atomizes"` | `propose` | `atomizes` | 0 | `454` | `204` | `295` | **`55.07%`** | `35.02%` | `1,787.69` |
| `"actuates"` | `reuse` | `actuates` | 1 | `457` | `208` | `299` | **`54.49%`** | `34.57%` | `1,703.79` |

### 2. Query Pipeline Token Totals Across 45 Evaluation Queries

| Metric | 45-Query Sum | Per-Query Mean | Per-Query Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| **Full-Vocabulary Classification Baseline** | `13,272` | `294.93` | `295` | `286` | `307` |
| **IBD Intent Classification Prompt (No Vocab Dump)** | `1,797` | `39.93` | `40` | `31` | `52` |
| **Intent-Classification Input Reduction vs Full Vocab** | **`86.46%` reduction** | **`86.46%`** | — | — | — |
| **Standard LLM Input Tokens (1 call/query)** | `2,922` | `64.93` | `65` | `56` | `77` |
| **Conventional BM25 RAG Input Tokens (1 call/query)** | `10,165` | `225.89` | `220` | `189` | `303` |
| **IBD QA Synthesis Input Tokens (Call 2 only)** | `14,321` | `318.24` | `257` | `93` | `1,082` |
| **IBD End-to-End Input Tokens (Cls Call 1 + QA Call 2)** | `16,118` | `358.18` | `299` | `131` | `1,119` |
| **IBD QA Input Reduction vs RAG** | **`-40.89%` (increase)** | `-38.73%` | `-21.80%` | `-312.98%` | `+61.22%` |

**Honest Interpretation:**
- `SynapseMemory` achieves real, substantial **decision-step** token savings: **`52.62%–55.07%`** on schema-lookup ingestion decisions (`32.53%–35.02%` two-step) and **`86.46%`** on query-intent classification (`40` tokens vs `295` tokens), with sub-millisecond memory lookup (`0.04 ms` median).
- However, **end-to-end QA input tokens are higher for IBD than BM25 RAG** (`median 299` E2E / `257` QA vs `220` RAG, mean `358.18` vs `225.89`) because IBD runs `2` AI calls per query and expands full depth-3 neighborhood subgraphs up to `1,082` tokens on high-degree hubs, even though single low-degree queries save up to `61.22%`.

---

## H. Latency and Memory Consumption Summary

- **Upfront Cold Costs:** State load `1.986 ms`; Qwen2.5-3B-4bit MLX load `572.452 ms` (`+1,037.03 MB` RSS); Engine A adjacency build `0.0475 ms`; BM25 index build `0.4323 ms`.
- **Warm Retrieval vs Total E2E Comparison:**
  - **BM25 RAG:** `0.141 ms` retrieval + `1,010.19 ms` generation = **`1,010.32 ms`** median E2E (`2,035.31 ms` p95).
  - **Standard LLM:** `0.0 ms` retrieval + `1,218.45 ms` generation = **`1,218.45 ms`** median E2E (`2,400.12 ms` p95).
  - **IBD + LLM:** `916.034 ms` graph retrieval (`914.903 ms` MLX intent classification + `1.06 ms` graph/node indexing/traversal) + `1,091.18 ms` generation = **`2,013.01 ms`** median E2E (`3,696.72 ms` p95).
- **Peak Traversal Allocation (`tracemalloc` delta):** A3 Control `1.95 KB` < A1 Baseline `2.93 KB` < A2 Virtual View `3.20 KB`.

---

## I. Data Integrity and Correctness Validation

All automated integrity checks in `FINAL_BENCHMARK_RESULTS.json["integrity_validation"]` passed with zero mutations:

- **Pre-Benchmark & Post-Benchmark Snapshot SHA-256 Parity (`state_unchanged_by_queries: True`):**
  - `.ibd_state.json`: `1c40aca6b0f1efce8d4544fee2f6ff1d4ad7c783b7be36738cea727a5279f170` (exact match)
  - `.ibd_synapse_memory.json`: `33293a56c1f5b679ba59b8f2694f3620bfb910194de0503942eb0f679186fd15` (exact match)
  - `.ibd_intent_synapse_map.json`: `fba67bd31b61b6839cb2c5313d54d4214df4e56d0c3cb3dd9892d2a9df85dd3f` (exact match)
- **Structural Validation Counts:**
  - `duplicate_nodes_in_snapshot`: `0`
  - `duplicate_synapses_in_snapshot`: `0`
  - `invalid_synapse_references`: `0`
  - `intent_map_unresolved_entries`: `0`
  - `synapse_memory_synced`: `True`
- **Traversal Parity:** Across all `45` queries (`BFS` and `DFS`), Engine A3 Control matched Engine A2's visited nodes (`mean 6.33`) and examined edges (`mean 10.22`) identically, proving zero-divergence intent filtering.

---

## J. Limitations and Failure Cases Observed

1. **Intent-Gate Recall Vulnerability:** When the 3B classifier misses an implicit secondary intent (especially `QUANTITY` on `Q06`, `Q17`, `Q20`, `Q26`, losing `4` full points vs RAG) or drops structural bridge predicates (`consists_of`, `connected_to` in `Q12`, `Q42`), strict intent pruning permanently hides answer-bearing edges.
2. **Double-LLM Latency Penalty:** Requiring Qwen2.5-3B twice (classification + answer synthesis) roughly doubles end-to-end query latency compared to BM25 RAG (`2,013.01 ms` vs `1,010.32 ms`) on a `156`-node graph where graph pruning saves microseconds (`0.02 ms`).
3. **Virtual Dispatch Overhead at Small Scale:** Iterating per-type repository dictionaries (`A2 = 0.02038 ms`) is slower than single flat adjacency-list iteration (`A1 = 0.00467 ms`, `A3 = 0.00196 ms`) when graphs have `<200` edges, though prior synthetic scaling tests (`10k–100k` nodes) showed virtual filtering wins once hub degrees grow large.
4. **Canonical Verb Normalization & Synonym Reuse Gaps:** During ingestion stress testing, `"is mounted inside"` bypassed `located_in` to create spurious `"mount_inside"`, `"is composed of"` mapped to `"has_part"` instead of `"consists_of"`, and `"rectifies"` was stored as stem `"rectify"`, yielding `33.33%` duplicate-synapse reuse and `50%` exact new-name match.
5. **High-Degree Neighborhood Token Bloat:** Depth-3 traversal around central nodes (`Engine`, `Internal Combustion Engine`) emits up to `1,082` QA prompt tokens—more than top-4 BM25 chunks (`303` max).

---

## K. Overall Technical Conclusions

| Evaluation Dimension | Best System | Measured Advantage |
|---|---|---|
| **Graph Edge Pruning Work** | **Engine A2 / A3 (IBD Intent Filter)** | `51.78%` fewer BFS edges (`29.82 → 10.22`) |
| **Pure Graph Traversal Speed** | **Engine A3 Control (Compact Adj-List on Active Graph)** | `0.00196 ms` BFS (`2.38x` faster than A1, `10.40x` faster than A2) |
| **QA Answer Accuracy & Completeness** | **Conventional BM25 RAG** | `88.89%` accuracy / `90.15%` completeness (vs IBD `73.33%`, SA `43.33%`) |
| **Retrieval Precision & Answer Groundedness** | **IBD + LLM** | `87.90%` precision (vs RAG `60.56%`), `89.10%` groundedness (vs RAG `72.13%`) |
| **Schema / Classification Decision Token Savings** | **IBD `SynapseMemory` + Minimal Classifier** | `52.6%–55.1%` decision-step savings; `86.46%` classifier prompt reduction |
| **End-to-End Token & Latency Efficiency** | **Conventional BM25 RAG** (Standard LLM lowest tokens) | `1,010.32 ms` E2E vs IBD `2,013.01 ms`; `220` med. input tokens vs IBD `299` |

**Bottom Line:** The evaluation confirms a clear, scientifically defensible tradeoff rather than a universal win:
- **Where IBD excels today:** Structured retrieval precision (`87.90%`), factual groundedness (`89.10%`), strict duplicate-node/integrity guarantees, zero-mutation querying, and `52.6%–86.5%` token reductions at the **schema-decision / intent-classification** step via `SynapseMemory`.
- **Where Conventional BM25 RAG currently wins:** Factoid recall (`90.52%`), QA accuracy (`88.89%`), single-pass latency (`1,010 ms`), and prompt size when operating on a clean `93`-chunk automotive corpus—because BM25 never suffers from missed intent tags (`QUANTITY`/`RELATIONSHIP` exclusions) or depth-3 graph bridge pruning.
- **Architectural Implication:** Combining fast non-LLM intent routing (or lexical fallback when IBD returns zero facts) and A3-style compact subgraph materialization would retain IBD's superior `87.9%` precision and `89.1%` groundedness while closing both the recall and latency gaps against RAG.
