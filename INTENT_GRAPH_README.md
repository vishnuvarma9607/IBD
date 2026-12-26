# IBD — Intent-Based Graph Reduction Benchmark (`INTENT_GRAPH_README.md`)

Controlled graph-processing benchmark isolating **Intent-Based Graph Reduction** from LLM inference, intent classification, and Engine C.

## Methodology Overview

Every benchmark query receives strictly:
- `query`: natural-language question string
- `expected_intents`: ground-truth intent list (e.g., `["FUNCTION"]`, `["PROCESS", "CAUSE"]`)

All three systems resolve the identical starting node deterministically via `IBDQueryEngine.resolve_query_nodes(query, entities=None, limit=1)` without consulting Qwen, `LocalSynapseAI`, or benchmark anchor metadata, and run **3 warm-up passes + 10 measured repetitions** via `time.perf_counter_ns()` (`max_depth=3`, `bidirectional=True`):

1. **System A (Traditional Complete Graph):** Unified forward/reverse adjacency list over all `156` nodes, `87` synapse types, and `157` synapses (`EngineA`).
2. **System B (IBD Intent-Filtered Virtual Graph):** `IntentSynapseMap` retrieval → mathematical set union (`duplicates_eliminated` tracked) → warm repository activation → repository-index incident node resolution + zero-copy `VirtualGraphView` → `EngineB` BFS/DFS.
3. **System C (Conventional Adjacency-List Control):** Flat adjacency list built strictly over System B's active nodes and synapses (`FlatAdjacencyControl`), verifying exact BFS/DFS reachability and separating pruning benefit from virtual-view dispatch overhead.

Separate deterministic synthetic scale runs (`10,000` and `50,000` nodes, `seed=42`) preserve the observed automotive out-degree and synapse-type frequency distributions and are stored/reported completely separately from the real dataset.

## Running the Benchmark

```bash
cd /Users/vishnuvarma/Downloads/IBD
/Users/vishnuvarma/qwen-env/bin/python benchmark_intent_graph.py
```

Running `benchmark_intent_graph.py` verifies pre/post SHA-256 hashes on `.ibd_state.json`, `.ibd_synapse_memory.json`, and `.ibd_intent_synapse_map.json` to guarantee zero mutation of stored state or previous benchmark reports (`BENCHMARK_REPORT.md`, `benchmark_results.*`, `intent_graph_benchmark.json`, `FINAL_BENCHMARK_*`).

## Generated Deliverables

| File | Description |
|---|---|
| `INTENT_GRAPH_REDUCTION_REPORT.md` | Full controlled evaluation report (Sections A–J) |
| `INTENT_GRAPH_REDUCTION_RESULTS.csv` | Aggregated metrics across Real (`45`, single/multi, by domain) and Synthetic (`10k`, `50k` separate) slices |
| `INTENT_GRAPH_REDUCTION_RESULTS.json` | Complete structured telemetry, SHA-256 hashes, cold costs, and per-query data |
| `INTENT_GRAPH_QUERY_BREAKDOWN.csv` | Per-query measurements for all `45` real automotive evaluation questions |
| `INTENT_GRAPH_README.md` | This execution guide and file inventory |
