"""Three graph processing engines:
- Engine A: Traditional BFS/DFS over a unified adjacency list (no intent filtering).
- Engine B: Intent-filtered dynamic graph using virtual views over indexed repositories.
- Engine C: Intent-filtered single-path best-synapse selection using deterministic scoring.
"""

from collections import deque
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Iterable, Optional, Sequence, Union

from .repositories import SynapseRepository, SynapseRepositoryRegistry, UniversalNodeRepository
from .schema import INTENT_MAPPING, Synapse

if TYPE_CHECKING:
    from .dynamic_registry import DynamicSynapseRegistry


@dataclass(slots=True)
class EngineAResult:
    visited_nodes: set[int]
    traversed_edges: list[Synapse]
    nodes_visited: int
    edges_examined: int
    preprocessing_ns: int
    traversal_ns: int
    total_execution_ns: int
    mode: str


@dataclass(slots=True)
class EngineBResult:
    intent: str
    visited_nodes: set[int]
    traversed_edges: list[Synapse]
    active_repo_count: int
    active_synapse_count: int
    candidate_outgoing_synapses: int
    edges_examined: int
    nodes_visited: int
    intent_resolution_ns: int
    repo_activation_ns: int
    graph_construction_ns: int
    candidate_retrieval_ns: int
    traversal_ns: int
    total_execution_ns: int
    mode: str


@dataclass(slots=True)
class EngineCResult:
    intent: str
    path_nodes: list[int]
    selected_synapses: list[Synapse]
    active_repo_count: int
    candidates_evaluated: int
    synapses_selected: int
    nodes_visited: int
    path_length: int
    intent_resolution_ns: int
    repo_activation_ns: int
    candidate_retrieval_ns: int
    synapse_selection_ns: int
    traversal_ns: int
    total_execution_ns: int


class EngineA:
    """Baseline traditional graph traversal using a unified adjacency list."""

    def __init__(self, node_repo: UniversalNodeRepository) -> None:
        self.node_repo = node_repo
        self._adj: dict[int, list[Synapse]] = {}
        self._rev_adj: dict[int, list[Synapse]] = {}
        self._built: bool = False

    def build_adjacency_list(
        self, synapses: Iterable[Synapse], include_reverse: bool = False
    ) -> int:
        """Build unified adjacency list from all synapses. Returns elapsed ns."""
        t0 = time.perf_counter_ns()
        adj: dict[int, list[Synapse]] = {}
        rev: dict[int, list[Synapse]] = {}
        for syn in synapses:
            bucket = adj.get(syn.source_id)
            if bucket is None:
                adj[syn.source_id] = [syn]
            else:
                bucket.append(syn)
            if include_reverse:
                rbucket = rev.get(syn.dest_id)
                if rbucket is None:
                    rev[syn.dest_id] = [syn]
                else:
                    rbucket.append(syn)
        self._adj = adj
        self._rev_adj = rev
        self._built = True
        return time.perf_counter_ns() - t0

    def clear_adjacency_list(self) -> None:
        self._adj = {}
        self._rev_adj = {}
        self._built = False

    def traverse(
        self,
        start_node: int,
        max_depth: int,
        mode: str = "bfs",
        synapses_for_cold_build: Optional[Iterable[Synapse]] = None,
        bidirectional: bool = False,
    ) -> EngineAResult:
        t_total_start = time.perf_counter_ns()
        preprocessing_ns = 0
        if not self._built:
            if synapses_for_cold_build is None:
                raise RuntimeError("EngineA adjacency list not built and no synapses provided.")
            preprocessing_ns = self.build_adjacency_list(
                synapses_for_cold_build, include_reverse=bidirectional
            )

        t_trav_start = time.perf_counter_ns()
        if start_node not in self.node_repo:
            t_end = time.perf_counter_ns()
            return EngineAResult(
                visited_nodes=set(),
                traversed_edges=[],
                nodes_visited=0,
                edges_examined=0,
                preprocessing_ns=preprocessing_ns,
                traversal_ns=t_end - t_trav_start,
                total_execution_ns=t_end - t_total_start,
                mode=mode,
            )

        adj = self._adj
        rev_adj = self._rev_adj
        visited: set[int] = {start_node}
        traversed_edges: list[Synapse] = []
        edges_examined = 0

        if mode == "bfs":
            queue: deque[tuple[int, int]] = deque([(start_node, 0)])
            while queue:
                u, depth = queue.popleft()
                if depth >= max_depth:
                    continue
                next_depth = depth + 1
                neighbors = adj.get(u)
                if neighbors:
                    for syn in neighbors:
                        edges_examined += 1
                        traversed_edges.append(syn)
                        v = syn.dest_id
                        if v not in visited:
                            visited.add(v)
                            queue.append((v, next_depth))
                if bidirectional:
                    in_neighbors = rev_adj.get(u)
                    if in_neighbors:
                        for syn in in_neighbors:
                            edges_examined += 1
                            traversed_edges.append(syn)
                            v = syn.source_id
                            if v not in visited:
                                visited.add(v)
                                queue.append((v, next_depth))
        elif mode == "dfs":
            stack: list[tuple[int, int]] = [(start_node, 0)]
            while stack:
                u, depth = stack.pop()
                if depth >= max_depth:
                    continue
                next_depth = depth + 1
                if bidirectional:
                    in_neighbors = rev_adj.get(u)
                    if in_neighbors:
                        for syn in reversed(in_neighbors):
                            edges_examined += 1
                            traversed_edges.append(syn)
                            v = syn.source_id
                            if v not in visited:
                                visited.add(v)
                                stack.append((v, next_depth))
                neighbors = adj.get(u)
                if neighbors:
                    for syn in reversed(neighbors):
                        edges_examined += 1
                        traversed_edges.append(syn)
                        v = syn.dest_id
                        if v not in visited:
                            visited.add(v)
                            stack.append((v, next_depth))
        else:
            raise ValueError(f"Unsupported traversal mode: {mode}")

        t_end = time.perf_counter_ns()
        return EngineAResult(
            visited_nodes=visited,
            traversed_edges=traversed_edges,
            nodes_visited=len(visited),
            edges_examined=edges_examined,
            preprocessing_ns=preprocessing_ns,
            traversal_ns=t_end - t_trav_start,
            total_execution_ns=t_end - t_total_start,
            mode=mode,
        )


class VirtualGraphView:
    """Zero-copy virtual graph view binding universal nodes to active synapse repositories."""

    __slots__ = ("node_repo", "active_repos", "active_node_ids")

    def __init__(
        self,
        node_repo: UniversalNodeRepository,
        active_repos: tuple[SynapseRepository, ...],
        active_node_ids: Optional[frozenset[int]] = None,
    ) -> None:
        self.node_repo = node_repo
        self.active_repos = active_repos
        self.active_node_ids = active_node_ids

    def get_outgoing_batches(self, source_id: int) -> list[list[Synapse]]:
        batches: list[list[Synapse]] = []
        for repo in self.active_repos:
            edges = repo.get_outgoing(source_id)
            if edges:
                batches.append(edges)
        return batches

    def get_incoming_batches(self, dest_id: int) -> list[list[Synapse]]:
        batches: list[list[Synapse]] = []
        for repo in self.active_repos:
            edges = repo.get_incoming(dest_id)
            if edges:
                batches.append(edges)
        return batches


def resolve_intent_types(
    intent: Union[str, Sequence[str]],
    dynamic_registry: Optional["DynamicSynapseRegistry"] = None,
) -> tuple[str, ...]:
    if isinstance(intent, str):
        key = intent.upper()
        if dynamic_registry is not None:
            types = dynamic_registry.get_types_for_intent(key)
            if types:
                return types
        types = INTENT_MAPPING.get(key)
        if types is None:
            raise ValueError(f"Unknown intent category: {intent}")
        return types

    # Multiple intents in one query
    intents_list = [i.strip().upper() for i in intent if i and i.strip()]
    if not intents_list:
        raise ValueError("At least one intent must be provided.")
    if dynamic_registry is not None:
        return dynamic_registry.get_types_for_intents(intents_list)

    seen: set[str] = set()
    ordered: list[str] = []
    for key in intents_list:
        mapped = INTENT_MAPPING.get(key)
        if mapped is None:
            raise ValueError(f"Unknown intent category: {key}")
        for st in mapped:
            if st not in seen:
                seen.add(st)
                ordered.append(st)
    return tuple(ordered)


def _format_intent_label(intent: Union[str, Sequence[str]]) -> str:
    if isinstance(intent, str):
        return intent.upper()
    return "+".join(i.strip().upper() for i in intent if i and i.strip())


class EngineB:
    """Intent-Filtered Dynamic Graph traversal over virtual views of active repositories."""

    def __init__(
        self,
        node_repo: UniversalNodeRepository,
        registry: SynapseRepositoryRegistry,
        dynamic_registry: Optional["DynamicSynapseRegistry"] = None,
    ) -> None:
        self.node_repo = node_repo
        self.registry = registry
        self.dynamic_registry = (
            dynamic_registry
            if dynamic_registry is not None
            else getattr(registry, "dynamic_registry", None)
        )

    def traverse(
        self,
        start_node: int,
        intent: Union[str, Sequence[str]],
        max_depth: int,
        mode: str = "bfs",
        warm: bool = True,
        explicit_synapse_types: Optional[Sequence[str]] = None,
        bidirectional: bool = False,
        precomputed_view: Optional[VirtualGraphView] = None,
    ) -> EngineBResult:
        t_total_start = time.perf_counter_ns()
        intent_label = _format_intent_label(intent)

        if precomputed_view is not None:
            intent_resolution_ns = 0
            repo_activation_ns = 0
            graph_construction_ns = 0
            view = precomputed_view
            active_repos = view.active_repos
        else:
            # 1. Resolve intent(s) -> synapse types dynamically from registry
            t0 = time.perf_counter_ns()
            synapse_types = (
                tuple(explicit_synapse_types)
                if explicit_synapse_types is not None
                else resolve_intent_types(intent, dynamic_registry=self.dynamic_registry)
            )
            t1 = time.perf_counter_ns()
            intent_resolution_ns = t1 - t0

            # 2. Activate only the corresponding synapse repositories
            t0 = time.perf_counter_ns()
            active_repos = (
                self.registry.activate_warm(synapse_types)
                if warm
                else self.registry.activate(synapse_types)
            )
            t1 = time.perf_counter_ns()
            repo_activation_ns = t1 - t0

            # 3. Construct zero-copy virtual graph view
            t0 = time.perf_counter_ns()
            view = VirtualGraphView(self.node_repo, active_repos)
            t1 = time.perf_counter_ns()
            graph_construction_ns = t1 - t0

        active_repo_count = len(active_repos)
        active_synapse_count = sum(len(r) for r in active_repos)

        # 4. Traverse using only active repositories
        t_trav_start = time.perf_counter_ns()
        candidate_retrieval_ns = 0
        candidate_outgoing_synapses = 0
        edges_examined = 0
        traversed_edges: list[Synapse] = []

        if start_node not in self.node_repo:
            t_end = time.perf_counter_ns()
            return EngineBResult(
                intent=intent_label,
                visited_nodes=set(),
                traversed_edges=[],
                active_repo_count=active_repo_count,
                active_synapse_count=active_synapse_count,
                candidate_outgoing_synapses=0,
                edges_examined=0,
                nodes_visited=0,
                intent_resolution_ns=intent_resolution_ns,
                repo_activation_ns=repo_activation_ns,
                graph_construction_ns=graph_construction_ns,
                candidate_retrieval_ns=0,
                traversal_ns=t_end - t_trav_start,
                total_execution_ns=t_end - t_total_start,
                mode=mode,
            )

        visited: set[int] = {start_node}

        if mode == "bfs":
            queue: deque[tuple[int, int]] = deque([(start_node, 0)])
            while queue:
                u, depth = queue.popleft()
                if depth >= max_depth:
                    continue

                tr0 = time.perf_counter_ns()
                batches = view.get_outgoing_batches(u)
                in_batches = view.get_incoming_batches(u) if bidirectional else []
                tr1 = time.perf_counter_ns()
                candidate_retrieval_ns += tr1 - tr0

                if not batches and not in_batches:
                    continue
                next_depth = depth + 1
                for batch in batches:
                    candidate_outgoing_synapses += len(batch)
                    for syn in batch:
                        edges_examined += 1
                        traversed_edges.append(syn)
                        v = syn.dest_id
                        if v not in visited:
                            visited.add(v)
                            queue.append((v, next_depth))
                for batch in in_batches:
                    candidate_outgoing_synapses += len(batch)
                    for syn in batch:
                        edges_examined += 1
                        traversed_edges.append(syn)
                        v = syn.source_id
                        if v not in visited:
                            visited.add(v)
                            queue.append((v, next_depth))
        elif mode == "dfs":
            stack: list[tuple[int, int]] = [(start_node, 0)]
            while stack:
                u, depth = stack.pop()
                if depth >= max_depth:
                    continue

                tr0 = time.perf_counter_ns()
                batches = view.get_outgoing_batches(u)
                in_batches = view.get_incoming_batches(u) if bidirectional else []
                tr1 = time.perf_counter_ns()
                candidate_retrieval_ns += tr1 - tr0

                if not batches and not in_batches:
                    continue
                next_depth = depth + 1
                for batch in reversed(in_batches):
                    candidate_outgoing_synapses += len(batch)
                    for syn in reversed(batch):
                        edges_examined += 1
                        traversed_edges.append(syn)
                        v = syn.source_id
                        if v not in visited:
                            visited.add(v)
                            stack.append((v, next_depth))
                for batch in reversed(batches):
                    candidate_outgoing_synapses += len(batch)
                    for syn in reversed(batch):
                        edges_examined += 1
                        traversed_edges.append(syn)
                        v = syn.dest_id
                        if v not in visited:
                            visited.add(v)
                            stack.append((v, next_depth))
        else:
            raise ValueError(f"Unsupported traversal mode: {mode}")

        t_end = time.perf_counter_ns()
        return EngineBResult(
            intent=intent_label,
            visited_nodes=visited,
            traversed_edges=traversed_edges,
            active_repo_count=active_repo_count,
            active_synapse_count=active_synapse_count,
            candidate_outgoing_synapses=candidate_outgoing_synapses,
            edges_examined=edges_examined,
            nodes_visited=len(visited),
            intent_resolution_ns=intent_resolution_ns,
            repo_activation_ns=repo_activation_ns,
            graph_construction_ns=graph_construction_ns,
            candidate_retrieval_ns=candidate_retrieval_ns,
            traversal_ns=t_end - t_trav_start,
            total_execution_ns=t_end - t_total_start,
            mode=mode,
        )


class EngineC:
    """Intent-Filtered Traversal with deterministic single-pass Best-Synapse Selection."""

    def __init__(
        self,
        node_repo: UniversalNodeRepository,
        registry: SynapseRepositoryRegistry,
        dynamic_registry: Optional["DynamicSynapseRegistry"] = None,
    ) -> None:
        self.node_repo = node_repo
        self.registry = registry
        self.dynamic_registry = (
            dynamic_registry
            if dynamic_registry is not None
            else getattr(registry, "dynamic_registry", None)
        )

    def traverse(
        self,
        start_node: int,
        intent: Union[str, Sequence[str]],
        max_depth: int,
        warm: bool = True,
        explicit_synapse_types: Optional[Sequence[str]] = None,
    ) -> EngineCResult:
        t_total_start = time.perf_counter_ns()
        intent_label = _format_intent_label(intent)

        # 1. Resolve intent(s) and compute deterministic per-type relevance weights
        t0 = time.perf_counter_ns()
        synapse_types = (
            tuple(explicit_synapse_types)
            if explicit_synapse_types is not None
            else resolve_intent_types(intent, dynamic_registry=self.dynamic_registry)
        )
        relevance_scores = {
            stype: max(0.2, 1.0 - idx * 0.1)
            for idx, stype in enumerate(synapse_types)
        }
        t1 = time.perf_counter_ns()
        intent_resolution_ns = t1 - t0

        # 2. Activate only corresponding synapse repositories
        t0 = time.perf_counter_ns()
        active_repos = (
            self.registry.activate_warm(synapse_types)
            if warm
            else self.registry.activate(synapse_types)
        )
        repo_relevances = tuple(
            (repo, relevance_scores[repo.synapse_type]) for repo in active_repos
        )
        t1 = time.perf_counter_ns()
        repo_activation_ns = t1 - t0

        t_trav_start = time.perf_counter_ns()
        candidate_retrieval_ns = 0
        synapse_selection_ns = 0
        candidates_evaluated = 0
        selected_synapses: list[Synapse] = []

        if start_node not in self.node_repo:
            t_end = time.perf_counter_ns()
            return EngineCResult(
                intent=intent_label,
                path_nodes=[],
                selected_synapses=[],
                active_repo_count=len(active_repos),
                candidates_evaluated=0,
                synapses_selected=0,
                nodes_visited=0,
                path_length=0,
                intent_resolution_ns=intent_resolution_ns,
                repo_activation_ns=repo_activation_ns,
                candidate_retrieval_ns=0,
                synapse_selection_ns=0,
                traversal_ns=t_end - t_trav_start,
                total_execution_ns=t_end - t_total_start,
            )

        current = start_node
        visited: set[int] = {start_node}
        path_nodes: list[int] = [start_node]

        for _ in range(max_depth):
            # 3. Retrieve outgoing candidates for current node from active repositories
            tr0 = time.perf_counter_ns()
            candidate_batches: list[tuple[list[Synapse], float]] = []
            for repo, rel in repo_relevances:
                edges = repo.get_outgoing(current)
                if edges:
                    candidate_batches.append((edges, rel))
            tr1 = time.perf_counter_ns()
            candidate_retrieval_ns += tr1 - tr0

            if not candidate_batches:
                break

            # 4 & 5. Single-pass deterministic maximum selection
            ts0 = time.perf_counter_ns()
            best_syn: Optional[Synapse] = None
            best_score = -1e18
            for edges, rel in candidate_batches:
                rel_term = 0.40 * rel
                for syn in edges:
                    candidates_evaluated += 1
                    if syn.dest_id in visited:
                        continue
                    meta = syn.metadata
                    priority = meta.get("priority", 1.0) if meta is not None else 1.0
                    score = rel_term + 0.25 * priority + 0.35 * syn.weight
                    if score > best_score:
                        best_score = score
                        best_syn = syn
            ts1 = time.perf_counter_ns()
            synapse_selection_ns += ts1 - ts0

            if best_syn is None:
                break

            # 6. Follow selected synapse to destination node
            selected_synapses.append(best_syn)
            current = best_syn.dest_id
            visited.add(current)
            path_nodes.append(current)

        t_end = time.perf_counter_ns()
        return EngineCResult(
            intent=intent_label,
            path_nodes=path_nodes,
            selected_synapses=selected_synapses,
            active_repo_count=len(active_repos),
            candidates_evaluated=candidates_evaluated,
            synapses_selected=len(selected_synapses),
            nodes_visited=len(path_nodes),
            path_length=len(selected_synapses),
            intent_resolution_ns=intent_resolution_ns,
            repo_activation_ns=repo_activation_ns,
            candidate_retrieval_ns=candidate_retrieval_ns,
            synapse_selection_ns=synapse_selection_ns,
            traversal_ns=t_end - t_trav_start,
            total_execution_ns=t_end - t_total_start,
        )
