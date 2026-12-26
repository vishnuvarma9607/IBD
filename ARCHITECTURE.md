# IBD Architecture Specification

## 1. Design Principles & Invariants

- **Strict Node/Relationship Separation**: `UniversalNodeRepository` stores `Node` objects exclusively (`node_id`, `canonical_name`, `core_knowledge`, `sub_information`, `category`, `metadata`, `provenance`, `validation_status`). Nodes never store incoming or outgoing edge lists.
- **Independently Indexed Synapse Repositories**: Each relationship type owns an isolated `SynapseRepository` with forward (`source_id -> list[Synapse]`) and reverse (`dest_id -> list[Synapse]`) indexes.
- **Zero-Copy Virtual Graph Construction**: `VirtualGraphView` binds `UniversalNodeRepository` to only the activated `SynapseRepository` tuple without duplicating nodes or copying edges.
- **Unbounded Extensible Vocabulary**: `DynamicSynapseRegistry` seeds the 67 foundational types and imposes no upper bound on registered synapse types.
- **Reuse-Before-Create Policy**: Semantic overlap detection prevents redundant relationship types when wording variations express an existing relationship.

---

## 2. Component Architecture

```text
  Raw Document (Text / Markdown / JSON)
                 │
                 ▼
     KnowledgeIngestionEngine (10-Stage Pipeline)
       ├──► UniversalNodeRepository (dedup, aliases, provenance)
       └──► DynamicSynapseRegistry (reuse or propose+validate new type)
                 │ (listener triggers dynamic repo creation without rebuilding existing repos)
                 ▼
     SynapseRepositoryRegistry (67 initial + N dynamic indexed repositories)
                 │
                 ▼
     IBDQueryEngine (Multi-Intent Detection + Fallback Retrieval)
       └──► VirtualGraphView ──► EngineB (BFS/DFS) & EngineC (Best-Synapse Path)
                                 [EngineA baseline available in explain-traversal]
```

### 2.1 Dynamic Synapse Registry (`graph_arch/dynamic_registry.py`)

Each registered relationship type is represented as a `SynapseTypeSpec` with:
- `type_id`, `canonical_name`, `semantic_definition`, `aliases`
- `source_constraints`, `dest_constraints`
- `applicable_intents`, `inverse_relationship`
- `version`, `created_at`, `source_and_evidence`, `validation_status`

When evaluating a candidate relationship phrase:
1. Exact canonical-name and alias lookup.
2. Directional/antonym guard (`causes` vs `caused_by`, `has_part` vs `part_of`, `increases` vs `decreases`, `precedes` vs `followed_by`, `greater_than` vs `less_than`, `similar_to` vs `different_from`).
3. Stemmed synonym, token-Jaccard, and character-trigram similarity against existing canonical names, aliases, and semantic definitions.
4. Proposals passing validation are registered, bound dynamically into the live `_intent_index`, assigned a new version, and paired with a newly allocated `SynapseRepository`.

### 2.2 Knowledge Ingestion Pipeline (`graph_arch/ingestion.py`)

1. **Raw Information** — format detection (`text`, `markdown`, `json`).
2. **Semantic Chunking** — heading/section/sentence segmentation or structured JSON record parsing.
3. **Entity Extraction** — component, system, fluid, phenomenon, process, and quantity extraction.
4. **Node Resolution** — duplicate entity detection & merging in `UniversalNodeRepository`.
5. **Relationship Extraction** — quantitative, conversion, transfer, phrase-rule, and SVO triple extraction.
6. **Synapse Classification** — predicate normalization and intent inference.
7. **Registry Lookup** — exact, alias, and semantic overlap checks against `DynamicSynapseRegistry`.
8. **Reuse or New-Type Proposal** — reuse existing types for synonyms; propose validated new types only for distinct semantics.
9. **Validation** — naming, semantic definition, intent binding, and overlap validation.
10. **Repository Storage** — dynamic repository provisioning and indexed synapse storage with full provenance.

### 2.3 Intent Classification, Synapse Set Union & Active Graph Traversal (`graph_arch/intent_classifier.py`, `graph_arch/intent_synapse_map.py`, `graph_arch/query.py`)

1. **Semantic Intent Classification (`IntentClassifier`)**: Evaluates incoming natural-language queries against the 15 foundational intent definitions using the local `Qwen2.5-3B-Instruct-4bit` MLX model via `LocalSynapseAI`, outputting `primary_intent`, `secondary_intents`, `entities`, and calibrated `confidence` (triggering fallback when `confidence < 0.55`).
2. **Intent-to-Synapse Set Union (`IntentSynapseMap`)**: Persists stable `syn_type_XXXX` ID sets `S(I)` in `.ibd_intent_synapse_map.json`, reconciles all entries against `DynamicSynapseRegistry` at startup (resolving `depends_on -> syn_type_0055:requires` explicitly), and computes deduplicated set union `S_ACTIVE = S(I1) ∪ S(I2) ∪ ... ∪ S(Ik)`.
3. **Automatic Intent Mapping for New Synapses**: During ingestion, `IntentClassifier.classify_synapse_intents()` evaluates newly registered synapse definitions against the 15 intents, inserts their stable `type_id` into matching `IntentSynapseMap` sets (or holds ambiguous proposals as `pending_validation`), and persists immediately.
4. **Virtual Active Graph Construction & BFS/DFS Traversal**: Resolves anchor nodes from `UniversalNodeRepository`, activates only `S_ACTIVE` repositories, constructs a zero-copy `VirtualGraphView` (with both forward and reverse index access), and executes `EngineB` BFS or DFS over the active graph (`EngineA` complete-graph baseline and `EngineC` greedy best-synapse path remain preserved).
