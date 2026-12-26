# IBD — Final Comprehensive Benchmark Suite (`BENCHMARK_README.md`)

Reproducibility guide and file inventory for the final comparative evaluation of the **Intent-Based Dynamic Graph Architecture (IBD)** in the Automotive Engineering domain.

## Environment & Prerequisites

- **Hardware Tested:** Apple M5 (10 CPU cores, 16 GB unified memory), macOS 27.0.1 (`arm64`)
- **Python Environment:** `/Users/vishnuvarma/qwen-env/bin/python` (Python `3.12.14`)
- **Inference Stack:** `mlx==0.32.2`, `mlx_lm==0.31.3` (`Device(gpu, 0)`)
- **Local Model:** `mlx-community/Qwen2.5-3B-Instruct-4bit` (cached locally in HuggingFace hub cache; decoding set identically across all systems to `temp=0.0`, `max_tokens=160` for QA)
- **Random Seed:** `42`

> All benchmark scripts operate read-only against the persisted `.ibd_state.json`, `.ibd_synapse_memory.json`, and `.ibd_intent_synapse_map.json` snapshot (verified via pre/post SHA-256 hashes), and isolated ingestion stress tests run in temporary in-memory/sandbox copies.

## Reproduction Steps

### 1. Regenerate Evaluation Questions & Ground Truth
```bash
cd /Users/vishnuvarma/Downloads/IBD
/Users/vishnuvarma/qwen-env/bin/python eval_dataset.py
```
Generates `EVALUATION_QUESTIONS.json` (`45` single- and multi-intent automotive questions across 6 domains, `seed=42`) and `GROUND_TRUTH_ANSWERS.json`.

### 2. Execute All 5 Benchmark Experiments
```bash
cd /Users/vishnuvarma/Downloads/IBD
/Users/vishnuvarma/qwen-env/bin/python run_final_benchmark.py
```
Executes:
- **Snapshot & Integrity Check:** Captures pre-benchmark SHA-256 hashes of IBD persistent state and validates zero duplicate nodes/synapses or dangling references.
- **Experiment A (Graph Traversal):** Runs `2` warm-up passes + `5` measured repetitions per query (`max_depth=3`, `bidirectional=True`) across Engine A1 (traditional complete-graph BFS/DFS), Engine A2 (IBD intent-filtered virtual graph BFS/DFS), Engine A3 Control (conventional flat adjacency-list BFS/DFS on A2's active subgraph), and Engine C (greedy best-synapse path selection, reported separately).
- **Experiments B & D (LLM Systems Comparison):** Runs Standard LLM, Conventional BM25 RAG (`top_k=4`), and IBD + LLM on identical `Qwen2.5-3B-Instruct-4bit` (`temp=0.0`, `max_tokens=160`), scoring Accuracy, Completeness, Groundedness, Retrieval Precision, Retrieval Recall, Citation Accuracy, and Latency.
- **Experiment C (Knowledge Ingestion Quality):** Evaluates entity/relationship extraction, classification/direction/provenance accuracy, duplicate node detection, synonym reuse, and new synapse registration/mapping inside an isolated sandbox state copy.
- **Experiment E (Tokenizer & Synapse Memory Savings):** Measures exact `Qwen2.5-3B-Instruct-4bit` tokenizer input/output counts across full-vocabulary baselines, minimal `SynapseMemory` candidate lookups, intent classification prompts, BM25 RAG prompts, and IBD QA/E2E prompts.
- **Post-Benchmark Integrity Check:** Re-hashes `.ibd_state.json`, `.ibd_synapse_memory.json`, and `.ibd_intent_synapse_map.json` to verify `state_unchanged_by_queries == True`.

## Deliverable Files Generated

| File | Description |
|---|---|
| `FINAL_BENCHMARK_REPORT.md` | Complete technical evaluation report (Sections A–K) |
| `FINAL_BENCHMARK_RESULTS.csv` | Per-question combined summary across traversal, accuracy, groundedness, and citations |
| `FINAL_BENCHMARK_RESULTS.json` | Complete structured telemetry, hardware specs, integrity hashes, and per-query records |
| `EVALUATION_QUESTIONS.json` | `45` domain-balanced automotive evaluation questions (`seed=42`) |
| `GROUND_TRUTH_ANSWERS.json` | Verified ground-truth facts, expected intents, and source citations |
| `GRAPH_TRAVERSAL_RESULTS.csv` | Experiment A timings, node/edge counts, edge reductions, and memory deltas (A1, A2, A3 Control, Engine C) |
| `LLM_COMPARISON_RESULTS.csv` | Experiment B/D per-question rubric scores, token counts, latencies, and answer previews |
| `INGESTION_QUALITY_RESULTS.json` | Experiment C precision, recall, synonym reuse, and schema evolution validation results |
| `TOKEN_COMPARISON_RESULTS.csv` | Experiment E tokenizer counts comparing full-vocabulary, `SynapseMemory`, RAG, and IBD prompts |
| `BENCHMARK_README.md` | This reproduction guide and file inventory |

## Preserved Prior Project Artifacts

Previous synthetic scale benchmarks and prototype validation artifacts remain untouched:
- `BENCHMARK_REPORT.md`, `benchmark_results.csv`, `benchmark_results.json`, `intent_graph_benchmark.json`
- `ARCHITECTURE.md`, `README.md`, `LICENSE`
