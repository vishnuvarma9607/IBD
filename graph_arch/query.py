"""Dynamic multi-intent query engine with fallback retrieval and JSON state persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any, Optional

from .automotive_seed import load_automotive_knowledge_base
from .dynamic_registry import DynamicSynapseRegistry
from .engines import EngineA, EngineB, EngineC, VirtualGraphView
from .ingestion import KnowledgeIngestionEngine
from .intent_synapse_map import ActiveSynapseSet, IntentSynapseMap
from .repositories import SynapseRepositoryRegistry, UniversalNodeRepository
from .schema import Node, Synapse

if TYPE_CHECKING:
    from .intent_classifier import IntentClassifier

_INTENT_KEYWORDS: dict[str, tuple[tuple[str, float], ...]] = {
    "DEFINITION": (
        ("what is", 1.0),
        ("define", 1.0),
        ("definition", 1.0),
        ("meaning", 0.9),
        ("is a", 0.6),
    ),
    "IDENTIFICATION": (
        ("identify", 1.0),
        ("which", 0.5),
        ("diagnose", 0.85),
        ("symptom", 0.9),
        ("detect", 0.7),
        ("monitor", 0.7),
        ("monitors", 0.7),
    ),
    "DESCRIPTION": (
        ("describe", 1.0),
        ("characteristics", 0.9),
        ("properties", 0.8),
        ("features", 0.8),
        ("overview", 0.75),
    ),
    "CLASSIFICATION": (
        ("type of", 0.9),
        ("category", 1.0),
        ("classify", 1.0),
        ("kind of", 0.9),
        ("subclass", 0.9),
    ),
    "COMPOSITION": (
        ("consist", 1.0),
        ("consists", 1.0),
        ("parts", 1.0),
        ("part of", 0.95),
        ("components", 1.0),
        ("made of", 0.95),
        ("composed of", 0.95),
        ("contains", 0.8),
        ("inside", 0.5),
    ),
    "FUNCTION": (
        ("function", 1.0),
        ("what does", 0.95),
        ("how does", 0.85),
        ("role", 0.85),
        ("perform", 0.8),
        ("cool", 0.75),
        ("cools", 0.85),
        ("lubricate", 0.85),
        ("lubricates", 0.85),
        ("charge", 0.75),
        ("charges", 0.85),
        ("actuate", 0.85),
        ("actuates", 0.85),
        ("regulate", 0.85),
        ("regulates", 0.85),
        ("control", 0.85),
        ("controls", 0.9),
        ("damp", 0.85),
        ("damps", 0.85),
        ("prevent", 0.8),
        ("prevents", 0.8),
    ),
    "PURPOSE": (
        ("purpose", 1.0),
        ("why", 0.85),
        ("intended for", 0.95),
        ("designed for", 0.9),
        ("goal", 0.8),
    ),
    "CAUSE": (
        ("cause", 1.0),
        ("causes", 1.0),
        ("caused by", 1.0),
        ("reason", 0.85),
        ("why does", 0.9),
        ("trigger", 0.9),
        ("lead to", 0.75),
    ),
    "EFFECT": (
        ("effect", 1.0),
        ("affect", 0.95),
        ("affects", 0.95),
        ("impact", 0.9),
        ("result in", 0.9),
        ("increase", 0.8),
        ("decrease", 0.8),
        ("reduce", 0.8),
    ),
    "PROCESS": (
        ("process", 1.0),
        ("how", 0.7),
        ("step", 0.9),
        ("stage", 0.9),
        ("stages", 0.95),
        ("stroke", 0.85),
        ("happens", 0.8),
        ("convert", 0.85),
        ("converts", 0.85),
        ("transform", 0.85),
        ("flow", 0.75),
        ("cycle", 0.8),
    ),
    "COMPARISON": (
        ("compare", 1.0),
        ("difference", 0.95),
        ("similar", 0.9),
        ("versus", 1.0),
        ("vs", 0.9),
        ("greater", 0.75),
        ("less", 0.75),
    ),
    "RELATIONSHIP": (
        ("relate", 0.95),
        ("related", 0.9),
        ("relationship", 1.0),
        ("connect", 0.9),
        ("connected", 0.9),
        ("interact", 0.9),
        ("depend", 0.85),
        ("relies", 0.85),
        ("supply", 0.8),
        ("supplies", 0.8),
        ("transfer", 0.8),
        ("transfers", 0.8),
    ),
    "LOCATION": (
        ("where", 1.0),
        ("located", 1.0),
        ("mounted", 0.95),
        ("installed", 0.95),
        ("position", 0.9),
        ("housed", 0.9),
    ),
    "PROCEDURE": (
        ("procedure", 1.0),
        ("tool", 0.9),
        ("service", 0.85),
        ("maintain", 0.8),
        ("steps to", 0.95),
    ),
    "QUANTITY": (
        ("voltage", 0.95),
        ("pressure", 0.95),
        ("rpm", 0.95),
        ("temperature", 0.9),
        ("how much", 0.95),
        ("how many", 0.95),
        ("value", 0.85),
        ("unit", 0.85),
        ("bar", 0.8),
        ("volt", 0.9),
        ("operate at", 0.9),
        ("operates at", 0.9),
        ("rated", 0.9),
    ),
}

_FALLBACK_INTENTS: tuple[str, ...] = (
    "DEFINITION",
    "COMPOSITION",
    "FUNCTION",
    "CAUSE",
    "LOCATION",
    "RELATIONSHIP",
    "QUANTITY",
)


@dataclass
class IntentDetectionResult:
    intents: list[str]
    confidence: float
    scores: dict[str, float]
    fallback_used: bool


@dataclass
class QueryResponse:
    question: str
    detected_intents: list[str]
    intent_confidence: float
    fallback_used: bool
    activated_synapse_types: list[str]
    anchor_nodes: list[dict[str, Any]]
    retrieved_nodes: list[dict[str, Any]]
    relationships_traversed: list[dict[str, Any]]
    reverse_relationships: list[dict[str, Any]]
    traversal_path: list[dict[str, Any]]
    supporting_sources: list[dict[str, Any]]
    engine_b_metrics: dict[str, Any]
    engine_c_metrics: dict[str, Any]
    engine_a_comparison: Optional[dict[str, Any]] = None
    active_synapse_ids: list[str] = field(default_factory=list)
    set_union_stats: dict[str, Any] = field(default_factory=dict)
    phase_timings_ms: dict[str, float] = field(default_factory=dict)
    traversal_mode: str = "bfs"
    bidirectional: bool = False


class IBDQueryEngine:
    """Orchestrates dynamic intent detection, virtual graph construction, and Engine B/C execution."""

    def __init__(
        self,
        node_repo: UniversalNodeRepository,
        dynamic_registry: DynamicSynapseRegistry,
        synapse_repos: SynapseRepositoryRegistry,
        intent_synapse_map: Optional[IntentSynapseMap] = None,
        intent_classifier: Optional["IntentClassifier"] = None,
    ) -> None:
        self.node_repo = node_repo
        self.dynamic_registry = dynamic_registry
        self.synapse_repos = synapse_repos
        self.intent_synapse_map = (
            intent_synapse_map
            if intent_synapse_map is not None
            else IntentSynapseMap(dynamic_registry)
        )
        self.intent_classifier = intent_classifier
        self.engine_b = EngineB(node_repo, synapse_repos, dynamic_registry=dynamic_registry)
        self.engine_c = EngineC(node_repo, synapse_repos, dynamic_registry=dynamic_registry)

    def detect_intents(
        self,
        question: str,
        confidence_threshold: float = 0.45,
        multi_intent_ratio: float = 0.60,
    ) -> IntentDetectionResult:
        q_low = question.lower().strip()
        q_tokens = set(re.findall(r"[a-z0-9]+", q_low))
        scores: dict[str, float] = {}

        for intent, kw_weights in _INTENT_KEYWORDS.items():
            total = 0.0
            for phrase, weight in kw_weights:
                if " " in phrase:
                    if phrase in q_low:
                        total += weight
                elif phrase in q_tokens:
                    total += weight
            if total > 0.0:
                scores[intent] = round(min(1.0, total / 1.2), 4)

        if not scores:
            return IntentDetectionResult(
                intents=list(_FALLBACK_INTENTS),
                confidence=0.20,
                scores={},
                fallback_used=True,
            )

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        top_intent, top_score = ranked[0]

        if top_score < confidence_threshold:
            # Low confidence: include detected top intent plus broad fallback intents
            merged = list(dict.fromkeys([top_intent, *_FALLBACK_INTENTS]))
            return IntentDetectionResult(
                intents=merged,
                confidence=top_score,
                scores=dict(ranked),
                fallback_used=True,
            )

        # Support multiple intents in one query when secondary intents score strongly
        selected = [top_intent]
        for intent, sc in ranked[1:]:
            if sc >= max(0.45, top_score * multi_intent_ratio):
                selected.append(intent)

        return IntentDetectionResult(
            intents=selected,
            confidence=top_score,
            scores=dict(ranked),
            fallback_used=False,
        )

    def resolve_query_nodes(
        self,
        question: str,
        entities: Optional[list[str]] = None,
        limit: int = 3,
    ) -> list[Node]:
        seen_ids: set[int] = set()
        resolved: list[Node] = []
        # Prefer explicit entity extractions from IntentClassifier when available
        for ent in entities or ():
            for node in self.node_repo.search_nodes(ent, limit=2):
                if node.node_id not in seen_ids:
                    seen_ids.add(node.node_id)
                    resolved.append(node)
                    if len(resolved) >= limit:
                        return resolved

        hits = self.node_repo.search_nodes(question, limit=limit)
        for node in hits:
            if node.node_id not in seen_ids:
                seen_ids.add(node.node_id)
                resolved.append(node)
                if len(resolved) >= limit:
                    return resolved
        if resolved:
            return resolved

        # Keyword token fallback over all nodes
        tokens = [t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) > 3]
        for tok in tokens:
            for node in self.node_repo.search_nodes(tok, limit=limit):
                if node.node_id not in seen_ids:
                    seen_ids.add(node.node_id)
                    resolved.append(node)
                    if len(resolved) >= limit:
                        return resolved
        return resolved

    def ask(
        self,
        question: str,
        max_depth: int = 3,
        include_engine_a_baseline: bool = False,
        traversal_mode: str = "bfs",
        bidirectional: bool = False,
    ) -> QueryResponse:
        t_total_start = time.perf_counter_ns()

        # 1. Intent classification (local Qwen2.5-3B IntentClassifier when attached)
        t0 = time.perf_counter_ns()
        extracted_entities: list[str] = []
        if self.intent_classifier is not None:
            cls_res = self.intent_classifier.classify_query(question)
            detected_intents = (
                list(dict.fromkeys([*cls_res.all_intents, *_FALLBACK_INTENTS]))
                if cls_res.fallback_used
                else cls_res.all_intents
            )
            intent_confidence = cls_res.confidence
            fallback_used = cls_res.fallback_used
            extracted_entities = cls_res.entities
        else:
            det = self.detect_intents(question)
            detected_intents = det.intents
            intent_confidence = det.confidence
            fallback_used = det.fallback_used
        intent_classification_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        # 2. Retrieve synapse sets from IntentSynapseMap & compute proper set union
        t_ret0 = time.perf_counter_ns()
        per_intent_sets = {
            intent: self.intent_synapse_map.get_synapse_ids(intent)
            for intent in detected_intents
        }
        synapse_set_retrieval_ms = (time.perf_counter_ns() - t_ret0) / 1_000_000.0

        t_union0 = time.perf_counter_ns()
        active_set: ActiveSynapseSet = self.intent_synapse_map.union_for_intents(detected_intents)
        synapse_types = active_set.synapse_names
        if fallback_used:
            non_empty_dynamic = [
                stype
                for stype in self.synapse_repos.registered_types()
                if (r := self.synapse_repos.get(stype)) is not None
                and len(r) > 0
                and stype not in synapse_types
            ]
            synapse_types = tuple(list(synapse_types) + non_empty_dynamic)
        set_union_ms = (time.perf_counter_ns() - t_union0) / 1_000_000.0

        # 3. Resolve relevant nodes from UniversalNodeRepository
        t_node0 = time.perf_counter_ns()
        anchor_nodes = self.resolve_query_nodes(question, entities=extracted_entities, limit=2)
        node_retrieval_ms = (time.perf_counter_ns() - t_node0) / 1_000_000.0

        # 4. Construct zero-copy virtual active graph over selected repositories
        t_graph0 = time.perf_counter_ns()
        active_repos = self.synapse_repos.activate(synapse_types)
        anchor_ids = {n.node_id for n in anchor_nodes}
        active_node_ids: set[int] = set(anchor_ids)
        for aid in anchor_ids:
            for repo in active_repos:
                for syn in repo.get_outgoing(aid):
                    active_node_ids.add(syn.dest_id)
                for syn in repo.get_incoming(aid):
                    active_node_ids.add(syn.source_id)
        virtual_view = VirtualGraphView(
            self.node_repo, active_repos, active_node_ids=frozenset(active_node_ids)
        )
        graph_construction_ms = (time.perf_counter_ns() - t_graph0) / 1_000_000.0

        union_stats = {
            "per_intent_sizes": {k: len(v) for k, v in per_intent_sets.items()},
            "total_before_union": active_set.total_before_union,
            "unique_after_union": len(active_repos),
            "duplicates_eliminated": active_set.duplicates_eliminated,
        }

        if not anchor_nodes:
            total_ms = (time.perf_counter_ns() - t_total_start) / 1_000_000.0
            return QueryResponse(
                question=question,
                detected_intents=detected_intents,
                intent_confidence=intent_confidence,
                fallback_used=fallback_used,
                activated_synapse_types=[r.synapse_type for r in active_repos],
                anchor_nodes=[],
                retrieved_nodes=[],
                relationships_traversed=[],
                reverse_relationships=[],
                traversal_path=[],
                supporting_sources=[],
                engine_b_metrics={"nodes_visited": 0, "edges_examined": 0, "traversal_ms": 0.0, "total_ms": 0.0},
                engine_c_metrics={"nodes_visited": 0, "candidates_evaluated": 0, "path_length": 0},
                engine_a_comparison=None,
                active_synapse_ids=list(active_set.ordered_ids),
                set_union_stats=union_stats,
                phase_timings_ms={
                    "intent_classification_ms": round(intent_classification_ms, 4),
                    "synapse_set_retrieval_ms": round(synapse_set_retrieval_ms, 4),
                    "set_union_ms": round(set_union_ms, 4),
                    "node_retrieval_ms": round(node_retrieval_ms, 4),
                    "graph_construction_ms": round(graph_construction_ms, 4),
                    "traversal_ms": 0.0,
                    "total_latency_ms": round(total_ms, 4),
                },
                traversal_mode=traversal_mode,
                bidirectional=bidirectional,
            )

        primary_anchor = anchor_nodes[0]

        # 5. Execute BFS or DFS on the virtual active graph (Engine B) + Engine C preserved
        res_b = self.engine_b.traverse(
            start_node=primary_anchor.node_id,
            intent=detected_intents,
            max_depth=max_depth,
            mode=traversal_mode,
            warm=True,
            explicit_synapse_types=synapse_types,
            bidirectional=bidirectional,
            precomputed_view=virtual_view,
        )
        res_c = self.engine_c.traverse(
            start_node=primary_anchor.node_id,
            intent=detected_intents,
            max_depth=max_depth,
            warm=True,
            explicit_synapse_types=synapse_types,
        )

        # Collect incoming (reverse-indexed) relationships for anchor node across active repos
        reverse_rels: list[dict[str, Any]] = []
        reverse_node_ids: set[int] = set()
        seen_rev_ids: set[int] = set()
        for repo in active_repos:
            for syn in repo.get_incoming(primary_anchor.node_id):
                if syn.synapse_id in seen_rev_ids:
                    continue
                seen_rev_ids.add(syn.synapse_id)
                reverse_node_ids.add(syn.source_id)
                reverse_rels.append(self._format_synapse(syn))

        all_node_ids = sorted(res_b.visited_nodes | reverse_node_ids)
        retrieved_nodes = [
            self._format_node(n)
            for nid in all_node_ids
            if (n := self.node_repo.get_node(nid)) is not None
        ]

        traversed_rels = [self._format_synapse(s) for s in res_b.traversed_edges]
        path_steps = self._format_path(res_c.path_nodes, res_c.selected_synapses)
        sources = self._collect_sources(all_node_ids, res_b.traversed_edges, reverse_rels)

        engine_a_comp: Optional[dict[str, Any]] = None
        if include_engine_a_baseline:
            engine_a = EngineA(self.node_repo)
            engine_a.build_adjacency_list(
                self.synapse_repos.all_synapses_iter(), include_reverse=bidirectional
            )
            res_a = engine_a.traverse(
                primary_anchor.node_id,
                max_depth=max_depth,
                mode=traversal_mode,
                bidirectional=bidirectional,
            )
            engine_a_comp = {
                "nodes_visited": res_a.nodes_visited,
                "edges_examined": res_a.edges_examined,
                "traversal_ms": round(res_a.traversal_ns / 1_000_000.0, 4),
                "edge_reduction_pct": (
                    round(((res_a.edges_examined - res_b.edges_examined) / res_a.edges_examined) * 100.0, 2)
                    if res_a.edges_examined > 0
                    else 0.0
                ),
            }

        traversal_ms = res_b.traversal_ns / 1_000_000.0
        total_ms = (time.perf_counter_ns() - t_total_start) / 1_000_000.0

        return QueryResponse(
            question=question,
            detected_intents=detected_intents,
            intent_confidence=intent_confidence,
            fallback_used=fallback_used,
            activated_synapse_types=[r.synapse_type for r in active_repos],
            anchor_nodes=[self._format_node(n) for n in anchor_nodes],
            retrieved_nodes=retrieved_nodes,
            relationships_traversed=traversed_rels,
            reverse_relationships=reverse_rels,
            traversal_path=path_steps,
            supporting_sources=sources,
            engine_b_metrics={
                "active_repo_count": res_b.active_repo_count,
                "nodes_visited": res_b.nodes_visited,
                "edges_examined": res_b.edges_examined,
                "traversal_ms": round(traversal_ms, 4),
                "total_ms": round(total_ms, 4),
            },
            engine_c_metrics={
                "nodes_visited": res_c.nodes_visited,
                "candidates_evaluated": res_c.candidates_evaluated,
                "synapses_selected": res_c.synapses_selected,
                "path_length": res_c.path_length,
                "total_ms": round(res_c.total_execution_ns / 1_000_000.0, 4),
            },
            engine_a_comparison=engine_a_comp,
            active_synapse_ids=list(active_set.ordered_ids),
            set_union_stats=union_stats,
            phase_timings_ms={
                "intent_classification_ms": round(intent_classification_ms, 4),
                "synapse_set_retrieval_ms": round(synapse_set_retrieval_ms, 4),
                "set_union_ms": round(set_union_ms, 4),
                "node_retrieval_ms": round(node_retrieval_ms, 4),
                "graph_construction_ms": round(graph_construction_ms, 4),
                "traversal_ms": round(traversal_ms, 4),
                "total_latency_ms": round(total_ms, 4),
            },
            traversal_mode=traversal_mode,
            bidirectional=bidirectional,
        )

    def explain_traversal(
        self,
        question: str,
        max_depth: int = 3,
        traversal_mode: str = "bfs",
        bidirectional: bool = False,
    ) -> QueryResponse:
        return self.ask(
            question,
            max_depth=max_depth,
            include_engine_a_baseline=True,
            traversal_mode=traversal_mode,
            bidirectional=bidirectional,
        )

    def _format_node(self, node: Node) -> dict[str, Any]:
        return {
            "node_id": node.node_id,
            "canonical_name": node.canonical_name,
            "category": node.category,
            "core_knowledge": node.core_knowledge,
            "sub_information": node.sub_information,
            "aliases": node.metadata.get("aliases", []),
            "provenance": node.provenance,
            "validation_status": node.validation_status,
        }

    def _format_synapse(self, syn: Synapse) -> dict[str, Any]:
        src = self.node_repo.get_node(syn.source_id)
        dst = self.node_repo.get_node(syn.dest_id)
        return {
            "synapse_id": syn.synapse_id,
            "source_id": syn.source_id,
            "source_name": src.canonical_name if src else str(syn.source_id),
            "synapse_type": syn.synapse_type,
            "dest_id": syn.dest_id,
            "dest_name": dst.canonical_name if dst else str(syn.dest_id),
            "weight": syn.weight,
            "metadata": syn.metadata or {},
        }

    def _format_path(
        self, path_nodes: list[int], selected_synapses: list[Synapse]
    ) -> list[dict[str, Any]]:
        if not path_nodes:
            return []
        steps: list[dict[str, Any]] = []
        for idx, syn in enumerate(selected_synapses):
            src = self.node_repo.get_node(syn.source_id)
            dst = self.node_repo.get_node(syn.dest_id)
            steps.append(
                {
                    "step": idx + 1,
                    "from_id": syn.source_id,
                    "from_name": src.canonical_name if src else str(syn.source_id),
                    "synapse_type": syn.synapse_type,
                    "to_id": syn.dest_id,
                    "to_name": dst.canonical_name if dst else str(syn.dest_id),
                    "weight": syn.weight,
                }
            )
        if not steps:
            root = self.node_repo.get_node(path_nodes[0])
            steps.append(
                {
                    "step": 0,
                    "from_id": path_nodes[0],
                    "from_name": root.canonical_name if root else str(path_nodes[0]),
                    "synapse_type": None,
                    "to_id": None,
                    "to_name": None,
                    "weight": 0.0,
                }
            )
        return steps

    def _collect_sources(
        self,
        node_ids: list[int],
        edges: list[Synapse],
        reverse_rels: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        seen: set[tuple[str, str]] = set()
        sources: list[dict[str, Any]] = []

        for syn in edges:
            meta = syn.metadata or {}
            src = str(meta.get("source", ""))
            ev = str(meta.get("evidence", ""))
            if src or ev:
                key = (src, ev)
                if key not in seen:
                    seen.add(key)
                    sources.append({"source": src, "evidence": ev})

        for rel in reverse_rels:
            meta = rel.get("metadata", {})
            src = str(meta.get("source", ""))
            ev = str(meta.get("evidence", ""))
            if src or ev:
                key = (src, ev)
                if key not in seen:
                    seen.add(key)
                    sources.append({"source": src, "evidence": ev})

        for nid in node_ids:
            node = self.node_repo.get_node(nid)
            if node and node.provenance:
                for src in node.provenance.get("sources", []):
                    for ev in node.provenance.get("evidence", []):
                        key = (str(src), str(ev))
                        if key not in seen:
                            seen.add(key)
                            sources.append({"source": str(src), "evidence": str(ev)})
        return sources


def create_automotive_ibd_system() -> tuple[
    UniversalNodeRepository,
    DynamicSynapseRegistry,
    SynapseRepositoryRegistry,
    KnowledgeIngestionEngine,
    IBDQueryEngine,
]:
    """Initialize a fresh IBD instance seeded with the Automotive Engineering knowledge base."""
    node_repo = UniversalNodeRepository()
    dynamic_registry = DynamicSynapseRegistry(seed_initial_67=True)
    synapse_repos = SynapseRepositoryRegistry(dynamic_registry=dynamic_registry)
    ingestion_engine = KnowledgeIngestionEngine(node_repo, dynamic_registry, synapse_repos)
    load_automotive_knowledge_base(ingestion_engine)
    synapse_repos.build_all_indexes()
    query_engine = IBDQueryEngine(node_repo, dynamic_registry, synapse_repos)
    return node_repo, dynamic_registry, synapse_repos, ingestion_engine, query_engine


def save_ibd_state(
    path: str | Path,
    node_repo: UniversalNodeRepository,
    dynamic_registry: DynamicSynapseRegistry,
    synapse_repos: SynapseRepositoryRegistry,
) -> None:
    nodes_data = [
        {
            "node_id": n.node_id,
            "canonical_name": n.canonical_name,
            "core_knowledge": n.core_knowledge,
            "sub_information": n.sub_information,
            "category": n.category,
            "metadata": n.metadata,
            "provenance": n.provenance,
            "validation_status": n.validation_status,
        }
        for n in node_repo.all_nodes()
    ]
    synapses_data = [asdict(s) for s in synapse_repos.all_synapses_iter()]
    payload = {
        "project": "IBD",
        "registry": dynamic_registry.to_dict(),
        "repo_manager_version": synapse_repos.version,
        "nodes": nodes_data,
        "synapses": synapses_data,
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_ibd_state(
    path: str | Path,
) -> tuple[
    UniversalNodeRepository,
    DynamicSynapseRegistry,
    SynapseRepositoryRegistry,
    KnowledgeIngestionEngine,
    IBDQueryEngine,
]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    dynamic_registry = DynamicSynapseRegistry.from_dict(data["registry"])
    node_repo = UniversalNodeRepository()
    nodes = [
        Node(
            node_id=int(n["node_id"]),
            core_knowledge=n["core_knowledge"],
            sub_information=n["sub_information"],
            metadata=dict(n.get("metadata", {})),
            canonical_name=n.get("canonical_name", n["core_knowledge"]),
            category=n.get("category", "General"),
            provenance=dict(n.get("provenance", {})),
            validation_status=n.get("validation_status", "validated"),
        )
        for n in data["nodes"]
    ]
    node_repo.bulk_load(nodes)

    synapse_repos = SynapseRepositoryRegistry(dynamic_registry=dynamic_registry)
    synapses = [
        Synapse(
            synapse_id=int(s["synapse_id"]),
            source_id=int(s["source_id"]),
            dest_id=int(s["dest_id"]),
            synapse_type=s["synapse_type"],
            weight=float(s.get("weight", 1.0)),
            metadata=s.get("metadata"),
        )
        for s in data["synapses"]
    ]
    synapse_repos.bulk_load(synapses, build_indexes=True)
    ingestion_engine = KnowledgeIngestionEngine(node_repo, dynamic_registry, synapse_repos)
    query_engine = IBDQueryEngine(node_repo, dynamic_registry, synapse_repos)
    return node_repo, dynamic_registry, synapse_repos, ingestion_engine, query_engine
