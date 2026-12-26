"""Correctness verification suite for the repository architecture and three engines."""

from collections import deque
from dataclasses import dataclass
from typing import Any

from .dataset import GeneratedDataset
from .engines import EngineA, EngineB, EngineC
from .repositories import SynapseRepositoryRegistry
from .schema import INTENT_MAPPING, SYNAPSE_TYPES, Synapse, validate_intent_mappings


@dataclass
class CorrectnessSummary:
    schema_valid: bool
    node_isolation_valid: bool
    repo_count: int
    reverse_index_valid: bool
    engine_a_bfs_matches_ref: bool
    engine_a_dfs_matches_ref: bool
    engine_b_bfs_matches_ref: bool
    engine_b_dfs_matches_ref: bool
    engine_c_valid_paths: bool
    engine_c_target_hit_rate: float
    engine_c_primary_hit_rate: float
    details: dict[str, Any]

    @property
    def all_passed(self) -> bool:
        return (
            self.schema_valid
            and self.node_isolation_valid
            and self.repo_count == 67
            and self.reverse_index_valid
            and self.engine_a_bfs_matches_ref
            and self.engine_a_dfs_matches_ref
            and self.engine_b_bfs_matches_ref
            and self.engine_b_dfs_matches_ref
            and self.engine_c_valid_paths
        )


def _reference_traverse(
    raw_synapses: list[Synapse],
    start_node: int,
    max_depth: int,
    allowed_types: set[str] | None,
    mode: str,
) -> tuple[set[int], set[int]]:
    """Independent reference BFS/DFS on an explicitly filtered adjacency list."""
    adj: dict[int, list[Synapse]] = {}
    for syn in raw_synapses:
        if allowed_types is not None and syn.synapse_type not in allowed_types:
            continue
        adj.setdefault(syn.source_id, []).append(syn)

    visited: set[int] = {start_node}
    edge_ids: set[int] = set()

    if mode == "bfs":
        queue: deque[tuple[int, int]] = deque([(start_node, 0)])
        while queue:
            u, d = queue.popleft()
            if d >= max_depth:
                continue
            for syn in adj.get(u, ()):
                edge_ids.add(syn.synapse_id)
                if syn.dest_id not in visited:
                    visited.add(syn.dest_id)
                    queue.append((syn.dest_id, d + 1))
    elif mode == "dfs":
        stack: list[tuple[int, int]] = [(start_node, 0)]
        while stack:
            u, d = stack.pop()
            if d >= max_depth:
                continue
            for syn in reversed(adj.get(u, ())):
                edge_ids.add(syn.synapse_id)
                if syn.dest_id not in visited:
                    visited.add(syn.dest_id)
                    stack.append((syn.dest_id, d + 1))
    else:
        raise ValueError(mode)

    return visited, edge_ids


def run_correctness_checks(
    dataset: GeneratedDataset,
    registry: SynapseRepositoryRegistry,
    engine_a: EngineA,
    engine_b: EngineB,
    engine_c: EngineC,
) -> CorrectnessSummary:
    """Run essential correctness checks for schema, repositories, and all three engines."""
    schema_info = validate_intent_mappings()
    schema_valid = bool(schema_info["all_67_covered"])

    # Verify Node objects store no synapse/edge fields
    sample_node = dataset.node_repo.get_node(0)
    node_isolation_valid = sample_node is not None and not hasattr(sample_node, "synapses") and not hasattr(sample_node, "edges")

    # Verify all 67 repositories exist and forward + reverse indexes agree on sample nodes
    repo_count = registry.repository_count()
    reverse_ok = True
    for stype in SYNAPSE_TYPES:
        repo = registry.get(stype)
        if repo is None:
            reverse_ok = False
            break
        syns = repo.all_synapses()
        if syns:
            sample_syn = syns[0]
            fwd_ids = {s.synapse_id for s in repo.get_outgoing(sample_syn.source_id)}
            rev_ids = {s.synapse_id for s in repo.get_incoming(sample_syn.dest_id)}
            if sample_syn.synapse_id not in fwd_ids or sample_syn.synapse_id not in rev_ids:
                reverse_ok = False
                break

    # Verify Engine A (BFS/DFS) and Engine B (BFS/DFS) against independent reference traversals
    a_bfs_ok = True
    a_dfs_ok = True
    b_bfs_ok = True
    b_dfs_ok = True
    c_valid_paths = True

    c_target_hits = 0
    c_primary_hits = 0
    per_query_details: list[dict[str, Any]] = []

    for q in dataset.queries:
        allowed = set(INTENT_MAPPING[q.intent])

        # Engine A BFS
        res_a_bfs = engine_a.traverse(q.source_node, q.max_depth, mode="bfs")
        ref_a_bfs_nodes, ref_a_bfs_edges = _reference_traverse(
            dataset.raw_synapses, q.source_node, q.max_depth, None, "bfs"
        )
        if res_a_bfs.visited_nodes != ref_a_bfs_nodes or {s.synapse_id for s in res_a_bfs.traversed_edges} != ref_a_bfs_edges:
            a_bfs_ok = False

        # Engine A DFS
        res_a_dfs = engine_a.traverse(q.source_node, q.max_depth, mode="dfs")
        ref_a_dfs_nodes, ref_a_dfs_edges = _reference_traverse(
            dataset.raw_synapses, q.source_node, q.max_depth, None, "dfs"
        )
        if res_a_dfs.visited_nodes != ref_a_dfs_nodes or {s.synapse_id for s in res_a_dfs.traversed_edges} != ref_a_dfs_edges:
            a_dfs_ok = False

        # Engine B BFS
        res_b_bfs = engine_b.traverse(q.source_node, q.intent, q.max_depth, mode="bfs", warm=True)
        ref_b_bfs_nodes, ref_b_bfs_edges = _reference_traverse(
            dataset.raw_synapses, q.source_node, q.max_depth, allowed, "bfs"
        )
        if res_b_bfs.visited_nodes != ref_b_bfs_nodes or {s.synapse_id for s in res_b_bfs.traversed_edges} != ref_b_bfs_edges:
            b_bfs_ok = False

        # Engine B DFS (note: repo order vs raw list order may differ for DFS tie-breaking on depth-limited paths,
        # so for Engine B DFS check against explicit per-repo filtered adjacency or verify same valid filtered traversal;
        # actually let's build the reference adjacency in the same repo-type order for exact DFS comparison!)
        res_b_dfs = engine_b.traverse(q.source_node, q.intent, q.max_depth, mode="dfs", warm=True)
        ordered_filtered_syns: list[Synapse] = []
        for stype in INTENT_MAPPING[q.intent]:
            repo = registry.get(stype)
            if repo is not None:
                ordered_filtered_syns.extend(repo.all_synapses())
        ref_b_dfs_nodes, ref_b_dfs_edges = _reference_traverse(
            ordered_filtered_syns, q.source_node, q.max_depth, allowed, "dfs"
        )
        if res_b_dfs.visited_nodes != ref_b_dfs_nodes or {s.synapse_id for s in res_b_dfs.traversed_edges} != ref_b_dfs_edges:
            b_dfs_ok = False

        # Engine C path validity & target coverage
        res_c = engine_c.traverse(q.source_node, q.intent, q.max_depth, warm=True)
        if res_c.path_length > q.max_depth or not res_c.path_nodes or res_c.path_nodes[0] != q.source_node:
            c_valid_paths = False
        for idx, syn in enumerate(res_c.selected_synapses):
            if (
                syn.synapse_type not in allowed
                or syn.source_id != res_c.path_nodes[idx]
                or syn.dest_id != res_c.path_nodes[idx + 1]
            ):
                c_valid_paths = False
                break

        path_set = set(res_c.path_nodes)
        hit_expected = bool(path_set & q.expected_targets)
        hit_primary = q.primary_target in path_set
        if hit_expected:
            c_target_hits += 1
        if hit_primary:
            c_primary_hits += 1

        # Also verify Engine B reaches all expected targets
        b_hit_expected = q.expected_targets.issubset(res_b_bfs.visited_nodes)

        per_query_details.append(
            {
                "intent": q.intent,
                "source_node": q.source_node,
                "engine_b_nodes": res_b_bfs.nodes_visited,
                "engine_b_reaches_all_targets": b_hit_expected,
                "engine_c_path_len": res_c.path_length,
                "engine_c_hit_expected_target": hit_expected,
                "engine_c_hit_primary_target": hit_primary,
            }
        )

    n_q = max(1, len(dataset.queries))
    return CorrectnessSummary(
        schema_valid=schema_valid,
        node_isolation_valid=node_isolation_valid,
        repo_count=repo_count,
        reverse_index_valid=reverse_ok,
        engine_a_bfs_matches_ref=a_bfs_ok,
        engine_a_dfs_matches_ref=a_dfs_ok,
        engine_b_bfs_matches_ref=b_bfs_ok,
        engine_b_dfs_matches_ref=b_dfs_ok,
        engine_c_valid_paths=c_valid_paths,
        engine_c_target_hit_rate=c_target_hits / n_q,
        engine_c_primary_hit_rate=c_primary_hits / n_q,
        details={
            "schema_info": schema_info,
            "per_query": per_query_details,
        },
    )
