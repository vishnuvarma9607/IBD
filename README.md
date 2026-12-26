# IBD — Intent-Based Dynamic Graph Architecture & Automotive Engineering Knowledge System

**IBD** is a self-contained Python 3.12 graph architecture implementing an independent universal node store, an extensible **Dynamic Synapse Registry** seeded with 67 foundational relationship types, independently indexed forward/reverse synapse repositories, zero-copy virtual graph construction, three traversal engines (`EngineA`, `EngineB`, `EngineC`), an AI-assisted **`KnowledgeIngestionEngine`**, and an **Automotive Engineering Knowledge Base**.

## Architecture Highlights

1. **Universal Node Repository** ([`graph_arch/repositories.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/repositories.py))
   - Central `UniversalNodeRepository` storing [`Node`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/schema.py) entities (`node_id`, `canonical_name`, `core_knowledge`, `sub_information`, `category`, `metadata`, `provenance`, `validation_status`).
   - Nodes store **zero** incoming or outgoing synapse references.
   - Includes duplicate entity detection and resolution via normalized names, aliases, singularization, and token-overlap matching.
2. **Dynamic Synapse Registry** ([`graph_arch/dynamic_registry.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/dynamic_registry.py))
   - Replaces a static 67-type limit with an extensible, versioned [`DynamicSynapseRegistry`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/dynamic_registry.py) seeded with the 67 initial types and **no hard upper limit**.
   - Every [`SynapseTypeSpec`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/schema.py) records `type_id`, `canonical_name`, `semantic_definition`, `aliases`, `source_constraints`, `dest_constraints`, `applicable_intents`, `inverse_relationship`, `version`, `created_at`, `source_and_evidence`, and `validation_status`.
   - Enforces semantic overlap and duplicate detection so wording variations reuse existing types instead of creating redundant relationships.
   - Dynamically maintains intent-to-synapse associations across the 15 foundational intents.
3. **Independently Indexed Synapse Repository Manager** ([`graph_arch/repositories.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/repositories.py))
   - [`SynapseRepositoryRegistry`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/repositories.py) dynamically creates new [`SynapseRepository`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/repositories.py) instances on demand without rebuilding existing repositories.
   - Maintains forward (`source_id`) and reverse (`dest_id`) indexes, versioning, lazy initialization, and safe updates/deletions.
4. **AI-Assisted Knowledge Ingestion Engine** ([`graph_arch/ingestion.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/ingestion.py))
   - [`KnowledgeIngestionEngine`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/ingestion.py) ingests Plain Text, Markdown, and JSON via a 10-stage pipeline:
     `Raw Information -> Semantic Chunking -> Entity Extraction -> Node Resolution -> Relationship Extraction -> Synapse Classification -> Registry Lookup -> Existing-Type Reuse or New-Type Proposal -> Validation -> Repository Storage`.
5. **Automotive Engineering Seed Knowledge Base** ([`graph_arch/automotive_seed.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/automotive_seed.py))
   - Covers Engine & Powertrain, Cooling & Lubrication, Braking Systems, Steering & Suspension, Electrical Systems, and Electric Vehicle Systems with full source references and evidence.
6. **Three Traversal Engines & Multi-Intent Query Pipeline** ([`graph_arch/engines.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/engines.py), [`graph_arch/query.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/query.py))
   - **Engine A**: Unfiltered BFS/DFS over a unified adjacency list (baseline).
   - **Engine B**: Dynamic intent-filtered BFS/DFS over a zero-copy `VirtualGraphView` (supports single and multi-intent queries plus fallback retrieval).
   - **Engine C**: Deterministic single-pass best-synapse path selection.
7. **Persistent Synapse Memory Layer** ([`graph_arch/synapse_memory.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/synapse_memory.py))
   - [`SynapseMemory`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/synapse_memory.py) stores **only** the canonical names of registered synapse types (persisted in `.ibd_synapse_memory.json`).
   - Initializes directly from `DynamicSynapseRegistry` (all 67 initial names + subsequently registered types), prevents duplicate or unregistered names, and survives restarts.
8. **Local Apple Silicon MLX AI Integration** ([`graph_arch/local_ai.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/local_ai.py))
   - [`LocalSynapseAI`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/local_ai.py) runs `mlx-community/Qwen2.5-3B-Instruct-4bit` locally on Apple Silicon GPU via `mlx-lm` (`/Users/vishnuvarma/qwen-env/bin/python` in-process or via automatic worker bridge from system Python).
   - Instructed explicitly with the Synapse Memory Layer system prompt and consults `SynapseMemory` (`search_memory`, `retrieve_relevant`, `check_exists`, `get_all_synapses`) instead of inserting the complete synapse vocabulary into every prompt.
9. **Intent-Based Synapse Set Activation (`IntentSynapseMap` & `IntentClassifier`)** ([`graph_arch/intent_synapse_map.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/intent_synapse_map.py), [`graph_arch/intent_classifier.py`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/intent_classifier.py))
   - [`IntentSynapseMap`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/intent_synapse_map.py) maps every foundational intent to a persistent set of stable synapse IDs (`syn_type_XXXX`) reconciled against `DynamicSynapseRegistry` (resolving `depends_on -> syn_type_0055:requires` explicitly without silent skipping), persisted in `.ibd_intent_synapse_map.json`.
   - [`IntentClassifier`](file:///Users/vishnuvarma/Downloads/IBD/graph_arch/intent_classifier.py) uses `Qwen2.5-3B-Instruct-4bit` via `LocalSynapseAI` to classify queries into single or multiple intents (`primary_intent`, `secondary_intents`, `entities`, `confidence`), and automatically maps newly registered synapses to applicable intents (holding ambiguous proposals as `pending_validation`).
   - Multi-intent queries compute mathematical set union `S_ACTIVE = S(I1) ∪ S(I2) ...`, construct a zero-copy `VirtualGraphView` with incoming + outgoing edges, and run BFS or DFS (`EngineB`) compared against complete-graph traversal (`EngineA`).

## Project Files

- `graph_arch/schema.py` — Foundational 67 synapse types, 15 intent mappings, `Node`, `Synapse`, `SynapseTypeSpec`.
- `graph_arch/dynamic_registry.py` — `DynamicSynapseRegistry` with semantic overlap/duplicate detection & stable ID lookups.
- `graph_arch/synapse_memory.py` — Persistent `SynapseMemory` storing canonical synapse type names synchronized with the registry.
- `graph_arch/local_ai.py` — `LocalSynapseAI` running `mlx-community/Qwen2.5-3B-Instruct-4bit` on Apple Silicon MLX GPU connected to `SynapseMemory`.
- `graph_arch/intent_synapse_map.py` — Persistent `IntentSynapseMap` (stable ID sets, registry reconciliation, mathematical set union).
- `graph_arch/intent_classifier.py` — `IntentClassifier` using local Qwen2.5-3B for query classification and automatic new-synapse intent mapping.
- `graph_arch/repositories.py` — `UniversalNodeRepository` (with entity deduplication) & `SynapseRepositoryRegistry` (with dynamic repo creation & safe CRUD).
- `graph_arch/engines.py` — `EngineA` (forward/bidirectional BFS/DFS), `EngineB` (virtual active graph BFS/DFS), `VirtualGraphView`, and `EngineC`.
- `graph_arch/ingestion.py` — 10-stage `KnowledgeIngestionEngine` (text, Markdown, JSON) with `LocalSynapseAI`, `SynapseMemory`, and `IntentClassifier` + `IntentSynapseMap` auto-mapping.
- `graph_arch/automotive_seed.py` — 6-domain Automotive Engineering knowledge base.
- `graph_arch/query.py` — `IBDQueryEngine` orchestrating intent classification, set union, virtual graph construction, and traversal.
- `cli.py` — Command-line interface (`ingest`, `ask`, `explain-traversal`, `show-synapse-types`, `show-intent-mappings`, `show-node`, `show-synapses`).
- `validate_ibd.py`, `validate_local_ai.py`, `validate_intent_activation.py` — Essential verification suites.
- `benchmark_intent_graph.py` & `intent_graph_benchmark.json` — Controlled Engine A vs Engine B (BFS & DFS) benchmark on the automotive dataset.
- `benchmark.py`, `benchmark_results.csv`, `benchmark_results.json`, `BENCHMARK_REPORT.md` — Preserved synthetic-scale benchmark suite & results.
- `ARCHITECTURE.md` — Detailed architecture documentation.

## Usage

Core IBD runs on Python 3.10+ (standard library only). Local MLX inference uses `/Users/vishnuvarma/qwen-env/bin/python` (`mlx 0.32.2`, `mlx-lm 0.31.3`, `mlx-community/Qwen2.5-3B-Instruct-4bit`), and `cli.py` / `LocalSynapseAI` automatically bridge to it when invoked from system `python3`.

### CLI Commands

```bash
python3 cli.py show-synapse-types
python3 cli.py show-intent-mappings
python3 cli.py show-node "Engine Overheating"
python3 cli.py show-synapses "Hydraulic Braking System"
python3 cli.py ask --use-local-ai --mode bfs --bidirectional "What causes engine overheating and how can it be prevented?"
python3 cli.py explain-traversal --use-local-ai --mode dfs --bidirectional "How does a connecting rod relate to the crankshaft?"
python3 cli.py ingest --use-local-ai path/to/document.md
```

### Run Validation & Benchmarks

```bash
/Users/vishnuvarma/qwen-env/bin/python validate_intent_activation.py
/Users/vishnuvarma/qwen-env/bin/python benchmark_intent_graph.py
/Users/vishnuvarma/qwen-env/bin/python validate_local_ai.py
python3 validate_ibd.py
python3 benchmark.py
```

## License

All Rights Reserved — Copyright (c) 2026 Vishnu Varma. See [LICENSE](LICENSE) for terms.
