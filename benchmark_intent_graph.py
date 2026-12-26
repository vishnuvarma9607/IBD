"""Controlled benchmark isolating Intent-Based Graph Reduction across:
- System A: Traditional Complete-Graph Adjacency List (BFS/DFS, no intent filter)
- System B: IBD Intent-Filtered Virtual Graph (IntentSynapseMap -> union -> active repos -> BFS/DFS)
- System C: Conventional Adjacency-List Control built over System B's exact active graph

Strictly excludes LLM calls, Qwen intent classification, document ingestion, and Engine C.
Logical inputs per query are strictly (query, expected_intents); start_node is resolved
identically and deterministically for all three systems via UniversalNodeRepository.
"""

from __future__ import annotations

from collections import Counter, deque
import csv
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import tracemalloc
from typing import Any, Callable, Sequence

from graph_arch.engines import EngineA, EngineB, VirtualGraphView
from graph_arch.intent_synapse_map import IntentSynapseMap
from graph_arch.query import IBDQueryEngine, load_ibd_state
from graph_arch.repositories import SynapseRepositoryRegistry, UniversalNodeRepository
from graph_arch.schema import SYNAPSE_TYPES, Node, Synapse

BASE_DIR = Path(__file__).resolve().parent
STATE_PATH = BASE_DIR / ".ibd_state.json"
MEM_PATH = BASE_DIR / ".ibd_synapse_memory.json"
IMAP_PATH = BASE_DIR / ".ibd_intent_synapse_map.json"
EVAL_QUESTIONS_PATH = BASE_DIR / "EVALUATION_QUESTIONS.json"
GROUND_TRUTH_PATH = BASE_DIR / "GROUND_TRUTH_ANSWERS.json"

OUT_JSON = BASE_DIR / "INTENT_GRAPH_REDUCTION_RESULTS.json"
OUT_SUMMARY_CSV = BASE_DIR / "INTENT_GRAPH_REDUCTION_RESULTS.csv"
OUT_QUERY_CSV = BASE_DIR / "INTENT_GRAPH_QUERY_BREAKDOWN.csv"

MAX_DEPTH = 3
WARMUP_REPS = 3
MEASURED_REPS = 10
RANDOM_SEED = 42


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _take_snapshot_hashes() -> dict[str, str]:
    return {
        "state_sha256": _sha256_file(STATE_PATH),
        "memory_sha256": _sha256_file(MEM_PATH),
        "intent_map_sha256": _sha256_file(IMAP_PATH),
    }


def _load_intent_map_readonly(dyn_reg: Any) -> IntentSynapseMap:
    """Load persisted IntentSynapseMap into memory without writing back to disk."""
    imap = IntentSynapseMap(registry=dyn_reg, storage_path=None)
    if IMAP_PATH.exists():
        raw = json.loads(IMAP_PATH.read_text(encoding="utf-8"))
        for intent, ids in raw.get("intent_synapse_sets", {}).items():
            imap._map[intent.strip().upper()] = {str(sid) for sid in ids}
        imap.reconcile_with_registry()
    return imap


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(0.95 * (len(s) - 1)))
    return s[idx]


def _bench_ns(fn: Callable[[], Any], warmups: int = WARMUP_REPS, reps: int = MEASURED_REPS) -> tuple[float, float, Any]:
    """Run warmups + measured repetitions via perf_counter_ns. Returns (median_ms, p95_ms, last_result)."""
    for _ in range(warmups):
        fn()
    samples_ms: list[float] = []
    last_val: Any = None
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        last_val = fn()
        samples_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
    return statistics.median(samples_ms), _p95(samples_ms), last_val


def _measure_peak_kb(fn: Callable[[], Any]) -> float:
    gc.collect()
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak / 1024.0, 4)


def _compute_incident_nodes_from_indexes(active_repos: tuple[Any, ...]) -> set[int]:
    """Use prebuilt repository forward & reverse hash indexes without scanning inactive repos."""
    incident: set[int] = set()
    for repo in active_repos:
        if not repo.is_indexed:
            repo.build_indexes()
        incident.update(repo._forward_index.keys())
        incident.update(repo._reverse_index.keys())
    return incident


class FlatAdjacencyControl:
    """System C (Control) & Reference Materialized Traversal over active synapses."""

    def __init__(self, valid_node_ids: set[int] | UniversalNodeRepository) -> None:
        self.valid_node_ids = valid_node_ids
        self.adj: dict[int, list[Synapse]] = {}
        self.rev_adj: dict[int, list[Synapse]] = {}
        self.active_synapses_count = 0
        self.incident_nodes: set[int] = set()

    def build_from_active_repos(self, active_repos: tuple[Any, ...]) -> None:
        adj: dict[int, list[Synapse]] = {}
        rev: dict[int, list[Synapse]] = {}
        inc: set[int] = set()
        count = 0
        for repo in active_repos:
            for syn in repo.all_synapses():
                count += 1
                inc.add(syn.source_id)
                inc.add(syn.dest_id)
                b = adj.get(syn.source_id)
                if b is None:
                    adj[syn.source_id] = [syn]
                else:
                    b.append(syn)
                rb = rev.get(syn.dest_id)
                if rb is None:
                    rev[syn.dest_id] = [syn]
                else:
                    rb.append(syn)
        self.adj = adj
        self.rev_adj = rev
        self.active_synapses_count = count
        self.incident_nodes = inc

    def traverse(self, start_node: int, max_depth: int, mode: str = "bfs", bidirectional: bool = True) -> dict[str, Any]:
        if start_node not in self.valid_node_ids:
            return {"visited": set(), "edges": [], "edge_ids": [], "edges_examined": 0}

        visited: set[int] = {start_node}
        traversed: list[Synapse] = []
        edges_examined = 0
        adj = self.adj
        rev_adj = self.rev_adj

        if mode == "bfs":
            q: deque[tuple[int, int]] = deque([(start_node, 0)])
            while q:
                u, depth = q.popleft()
                if depth >= max_depth:
                    continue
                nd = depth + 1
                for syn in adj.get(u, ()):
                    edges_examined += 1
                    traversed.append(syn)
                    v = syn.dest_id
                    if v not in visited:
                        visited.add(v)
                        q.append((v, nd))
                if bidirectional:
                    for syn in rev_adj.get(u, ()):
                        edges_examined += 1
                        traversed.append(syn)
                        v = syn.source_id
                        if v not in visited:
                            visited.add(v)
                            q.append((v, nd))
        elif mode == "dfs":
            stack: list[tuple[int, int]] = [(start_node, 0)]
            while stack:
                u, depth = stack.pop()
                if depth >= max_depth:
                    continue
                nd = depth + 1
                if bidirectional:
                    in_list = rev_adj.get(u)
                    if in_list:
                        for syn in reversed(in_list):
                            edges_examined += 1
                            traversed.append(syn)
                            v = syn.source_id
                            if v not in visited:
                                visited.add(v)
                                stack.append((v, nd))
                out_list = adj.get(u)
                if out_list:
                    for syn in reversed(out_list):
                        edges_examined += 1
                        traversed.append(syn)
                        v = syn.dest_id
                        if v not in visited:
                            visited.add(v)
                            stack.append((v, nd))
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        return {
            "visited": visited,
            "edges": traversed,
            "edge_ids": [s.synapse_id for s in traversed],
            "unique_edge_ids": {s.synapse_id for s in traversed},
            "edges_examined": edges_examined,
        }


def _independent_reference_traversal(
    start_node: int,
    active_repos: tuple[Any, ...],
    valid_nodes: UniversalNodeRepository,
    max_depth: int,
    mode: str,
) -> tuple[set[int], set[int]]:
    """Independent reference BFS/DFS on an explicitly materialized edge list for active types."""
    fwd: dict[int, list[Synapse]] = {}
    rev: dict[int, list[Synapse]] = {}
    for repo in active_repos:
        for syn in repo.all_synapses():
            fwd.setdefault(syn.source_id, []).append(syn)
            rev.setdefault(syn.dest_id, []).append(syn)

    if start_node not in valid_nodes:
        return set(), set()

    visited = {start_node}
    seen_edges: set[int] = set()
    if mode == "bfs":
        q = deque([(start_node, 0)])
        while q:
            u, d = q.popleft()
            if d >= max_depth:
                continue
            for syn in fwd.get(u, ()):
                seen_edges.add(syn.synapse_id)
                if syn.dest_id not in visited:
                    visited.add(syn.dest_id)
                    q.append((syn.dest_id, d + 1))
            for syn in rev.get(u, ()):
                seen_edges.add(syn.synapse_id)
                if syn.source_id not in visited:
                    visited.add(syn.source_id)
                    q.append((syn.source_id, d + 1))
    else:
        stack = [(start_node, 0)]
        while stack:
            u, d = stack.pop()
            if d >= max_depth:
                continue
            for syn in reversed(rev.get(u, ())):
                seen_edges.add(syn.synapse_id)
                if syn.source_id not in visited:
                    visited.add(syn.source_id)
                    stack.append((syn.source_id, d + 1))
            for syn in reversed(fwd.get(u, ())):
                seen_edges.add(syn.synapse_id)
                if syn.dest_id not in visited:
                    visited.add(syn.dest_id)
                    stack.append((syn.dest_id, d + 1))
    return visited, seen_edges


def _pct_reduction(base: float, reduced: float) -> float:
    if base <= 0:
        return 0.0
    return ((base - reduced) / base) * 100.0


def _speedup(base_ms: float, new_ms: float) -> float:
    if new_ms <= 0:
        return 0.0
    return base_ms / new_ms


def _benchmark_query_workload(
    node_repo: UniversalNodeRepository,
    syn_repos: SynapseRepositoryRegistry,
    intent_map: IntentSynapseMap,
    engine_a: EngineA,
    engine_b: EngineB,
    queries: list[dict[str, Any]],
    resolve_start_fn: Callable[[dict[str, Any]], tuple[int, str, float, float]],
    gt_map: dict[str, dict[str, Any]] | None = None,
    measure_cold_activation: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    complete_nodes = len(node_repo)
    complete_types = syn_repos.repository_count()
    complete_synapses = syn_repos.total_synapses()

    # Pre-create one-time sandbox repo copy for cold activation timing if requested
    cold_cache: dict[tuple[str, ...], float] = {}
    rows: list[dict[str, Any]] = []

    for spec in queries:
        qid = spec["question_id"]
        domain = spec["domain"]
        query_text = spec["question"]
        intents = list(spec["expected_intents"])

        # Deterministic shared start-node resolution (identical across A, B, C)
        start_node_id, start_node_name, node_res_med_ms, node_res_p95_ms = resolve_start_fn(spec)

        # Phase 1: Intent mapping retrieval
        ret_med_ms, ret_p95_ms, _ = _bench_ns(
            lambda: [intent_map.get_synapse_ids(i) for i in intents]
        )

        # Phase 2: Synapse set union (S_ACTIVE = S(I1) U ... U S(Ik))
        union_med_ms, union_p95_ms, active_set = _bench_ns(
            lambda: intent_map.union_for_intents(intents)
        )

        # Phase 3: Repository activation (warm + cold separate)
        act_med_ms, act_p95_ms, active_repos = _bench_ns(
            lambda: syn_repos.activate_warm(active_set.synapse_names)
        )
        if measure_cold_activation:
            type_key = active_set.synapse_names
            if type_key not in cold_cache:
                # Clear and rebuild ONLY those target repos' indexes inside a temporary registry clone
                tmp_reg = SynapseRepositoryRegistry(dynamic_registry=intent_map.registry)
                for st in type_key:
                    src_r = syn_repos.get(st)
                    dst_r = tmp_reg.ensure_repository(st)
                    if src_r is not None:
                        for s in src_r.all_synapses():
                            dst_r.add_synapse(s, update_index=False)
                t_c0 = time.perf_counter_ns()
                tmp_reg.activate(type_key)
                cold_cache[type_key] = (time.perf_counter_ns() - t_c0) / 1_000_000.0
            repo_act_cold_ms = cold_cache[type_key]
        else:
            repo_act_cold_ms = 0.0

        # Phase 4: Active graph construction (index-based incident node IDs + zero-copy VirtualGraphView)
        def _construct_b() -> tuple[set[int], VirtualGraphView]:
            inc = _compute_incident_nodes_from_indexes(active_repos)
            view = VirtualGraphView(node_repo, active_repos, active_node_ids=frozenset(inc))
            return inc, view

        b_build_med_ms, b_build_p95_ms, (incident_nodes, virtual_view) = _bench_ns(_construct_b)

        active_graph_synapses = sum(len(r) for r in active_repos)
        active_graph_incident_nodes = len(incident_nodes)

        # System C: Conventional Flat Adjacency List built from System B's active repos
        ctrl = FlatAdjacencyControl(node_repo)
        c_build_med_ms, c_build_p95_ms, _ = _bench_ns(
            lambda: ctrl.build_from_active_repos(active_repos)
        )

        # Traversal benchmarks (3 warmups + 10 measured reps each)
        a_bfs_med, a_bfs_p95, res_a_bfs = _bench_ns(
            lambda: engine_a.traverse(start_node_id, MAX_DEPTH, mode="bfs", bidirectional=True)
        )
        a_dfs_med, a_dfs_p95, res_a_dfs = _bench_ns(
            lambda: engine_a.traverse(start_node_id, MAX_DEPTH, mode="dfs", bidirectional=True)
        )

        b_bfs_med, b_bfs_p95, res_b_bfs = _bench_ns(
            lambda: engine_b.traverse(
                start_node_id,
                intents,
                MAX_DEPTH,
                mode="bfs",
                bidirectional=True,
                precomputed_view=virtual_view,
            )
        )
        b_dfs_med, b_dfs_p95, res_b_dfs = _bench_ns(
            lambda: engine_b.traverse(
                start_node_id,
                intents,
                MAX_DEPTH,
                mode="dfs",
                bidirectional=True,
                precomputed_view=virtual_view,
            )
        )

        c_bfs_med, c_bfs_p95, res_c_bfs = _bench_ns(
            lambda: ctrl.traverse(start_node_id, MAX_DEPTH, mode="bfs", bidirectional=True)
        )
        c_dfs_med, c_dfs_p95, res_c_dfs = _bench_ns(
            lambda: ctrl.traverse(start_node_id, MAX_DEPTH, mode="dfs", bidirectional=True)
        )

        # Memory measurements (tracemalloc peak KB)
        a_mem_kb = _measure_peak_kb(lambda: engine_a.traverse(start_node_id, MAX_DEPTH, mode="bfs", bidirectional=True))
        b_construct_mem_kb = _measure_peak_kb(_construct_b)
        b_bfs_mem_kb = _measure_peak_kb(
            lambda: engine_b.traverse(
                start_node_id, intents, MAX_DEPTH, mode="bfs", bidirectional=True, precomputed_view=virtual_view
            )
        )
        c_build_mem_kb = _measure_peak_kb(lambda: FlatAdjacencyControl(node_repo).build_from_active_repos(active_repos))
        c_bfs_mem_kb = _measure_peak_kb(lambda: ctrl.traverse(start_node_id, MAX_DEPTH, mode="bfs", bidirectional=True))

        # Complete operation latency (median sums per query)
        a_bfs_e2e = node_res_med_ms + a_bfs_med
        a_dfs_e2e = node_res_med_ms + a_dfs_med
        b_overhead = node_res_med_ms + ret_med_ms + union_med_ms + act_med_ms + b_build_med_ms
        b_bfs_e2e = b_overhead + b_bfs_med
        b_dfs_e2e = b_overhead + b_dfs_med
        c_overhead = node_res_med_ms + ret_med_ms + union_med_ms + act_med_ms + c_build_med_ms
        c_bfs_e2e = c_overhead + c_bfs_med
        c_dfs_e2e = c_overhead + c_dfs_med

        # Correctness & parity verification (Section 5)
        active_type_set = set(active_set.synapse_names)
        active_synapse_ids = {s.synapse_id for r in active_repos for s in r.all_synapses()}
        b_bfs_edge_ids = {s.synapse_id for s in res_b_bfs.traversed_edges}
        b_dfs_edge_ids = {s.synapse_id for s in res_b_dfs.traversed_edges}

        all_nodes_valid = all(nid in node_repo for nid in incident_nodes)
        all_syns_valid = all(r.synapse_type in active_type_set for r in active_repos)
        no_inactive_b = all(s.synapse_type in active_type_set for s in res_b_bfs.traversed_edges) and all(
            s.synapse_type in active_type_set for s in res_b_dfs.traversed_edges
        )
        c_matches_b_active = (
            ctrl.incident_nodes == incident_nodes
            and ctrl.active_synapses_count == active_graph_synapses
            and {sid for r in active_repos for sid in (s.synapse_id for s in r.all_synapses())} == active_synapse_ids
        )
        parity_bc = (
            res_b_bfs.visited_nodes == res_c_bfs["visited"]
            and res_b_dfs.visited_nodes == res_c_dfs["visited"]
            and b_bfs_edge_ids == res_c_bfs["unique_edge_ids"]
            and b_dfs_edge_ids == res_c_dfs["unique_edge_ids"]
            and res_b_bfs.edges_examined == res_c_bfs["edges_examined"]
            and res_b_dfs.edges_examined == res_c_dfs["edges_examined"]
        )
        ref_bfs_nodes, ref_bfs_edges = _independent_reference_traversal(
            start_node_id, active_repos, node_repo, MAX_DEPTH, "bfs"
        )
        ref_dfs_nodes, ref_dfs_edges = _independent_reference_traversal(
            start_node_id, active_repos, node_repo, MAX_DEPTH, "dfs"
        )
        parity_b_ref = (
            res_b_bfs.visited_nodes == ref_bfs_nodes
            and res_b_dfs.visited_nodes == ref_dfs_nodes
            and b_bfs_edge_ids == ref_bfs_edges
            and b_dfs_edge_ids == ref_dfs_edges
        )

        # Recall / Mapping Audit vs Ground Truth (Real Dataset only)
        missing_rels_from_intent: list[str] = []
        missing_gt_nodes_vs_a: list[str] = []
        if gt_map and qid in gt_map:
            gt = gt_map[qid]
            exp_rels = {r[1] for r in gt.get("expected_relationships", [])}
            missing_rels_from_intent = sorted(exp_rels - active_type_set)
            exp_node_ids = set()
            for ename in gt.get("expected_nodes", []):
                dn = node_repo.find_duplicate(ename)
                if dn is not None:
                    exp_node_ids.add(dn.node_id)
            lost_ids = (exp_node_ids & res_a_bfs.visited_nodes) - res_b_bfs.visited_nodes
            missing_gt_nodes_vs_a = sorted(
                node_repo.get_node(nid).canonical_name for nid in lost_ids if node_repo.get_node(nid)
            )

        row = {
            "question_id": qid,
            "domain": domain,
            "query": query_text,
            "intents": "|".join(intents),
            "is_multi_intent": len(intents) > 1,
            "start_node_id": start_node_id,
            "start_node_name": start_node_name,
            "complete_nodes": complete_nodes,
            "complete_synapse_types": complete_types,
            "complete_synapses": complete_synapses,
            "activated_synapse_types": len(active_repos),
            "distinct_activated_synapse_ids": active_set.unique_after_union,
            "duplicates_eliminated_in_union": active_set.duplicates_eliminated,
            "active_graph_incident_nodes": active_graph_incident_nodes,
            "active_graph_synapses": active_graph_synapses,
            "active_node_reduction_pct": round(_pct_reduction(complete_nodes, active_graph_incident_nodes), 2),
            "active_synapse_reduction_pct": round(_pct_reduction(complete_synapses, active_graph_synapses), 2),
            "a_bfs_nodes_visited": res_a_bfs.nodes_visited,
            "b_bfs_nodes_visited": res_b_bfs.nodes_visited,
            "c_bfs_nodes_visited": len(res_c_bfs["visited"]),
            "bfs_traversed_node_reduction_pct": round(
                _pct_reduction(res_a_bfs.nodes_visited, res_b_bfs.nodes_visited), 2
            ),
            "a_bfs_edges_examined": res_a_bfs.edges_examined,
            "b_bfs_edges_examined": res_b_bfs.edges_examined,
            "c_bfs_edges_examined": res_c_bfs["edges_examined"],
            "b_bfs_unique_reachable_edges": len(b_bfs_edge_ids),
            "bfs_examined_synapse_reduction_pct": round(
                _pct_reduction(res_a_bfs.edges_examined, res_b_bfs.edges_examined), 2
            ),
            "a_dfs_nodes_visited": res_a_dfs.nodes_visited,
            "b_dfs_nodes_visited": res_b_dfs.nodes_visited,
            "c_dfs_nodes_visited": len(res_c_dfs["visited"]),
            "dfs_traversed_node_reduction_pct": round(
                _pct_reduction(res_a_dfs.nodes_visited, res_b_dfs.nodes_visited), 2
            ),
            "a_dfs_edges_examined": res_a_dfs.edges_examined,
            "b_dfs_edges_examined": res_b_dfs.edges_examined,
            "c_dfs_edges_examined": res_c_dfs["edges_examined"],
            "b_dfs_unique_reachable_edges": len(b_dfs_edge_ids),
            "dfs_examined_synapse_reduction_pct": round(
                _pct_reduction(res_a_dfs.edges_examined, res_b_dfs.edges_examined), 2
            ),
            "node_resolution_ms": round(node_res_med_ms, 5),
            "node_resolution_p95_ms": round(node_res_p95_ms, 5),
            "intent_map_retrieval_ms": round(ret_med_ms, 5),
            "intent_map_retrieval_p95_ms": round(ret_p95_ms, 5),
            "synapse_set_union_ms": round(union_med_ms, 5),
            "synapse_set_union_p95_ms": round(union_p95_ms, 5),
            "repo_activation_ms": round(act_med_ms, 5),
            "repo_activation_p95_ms": round(act_p95_ms, 5),
            "repo_activation_cold_ms": round(repo_act_cold_ms, 5),
            "b_graph_construction_ms": round(b_build_med_ms, 5),
            "b_graph_construction_p95_ms": round(b_build_p95_ms, 5),
            "c_build_ms": round(c_build_med_ms, 5),
            "c_build_p95_ms": round(c_build_p95_ms, 5),
            "a_bfs_trav_median_ms": round(a_bfs_med, 5),
            "a_bfs_trav_p95_ms": round(a_bfs_p95, 5),
            "b_bfs_trav_median_ms": round(b_bfs_med, 5),
            "b_bfs_trav_p95_ms": round(b_bfs_p95, 5),
            "c_bfs_trav_median_ms": round(c_bfs_med, 5),
            "c_bfs_trav_p95_ms": round(c_bfs_p95, 5),
            "a_dfs_trav_median_ms": round(a_dfs_med, 5),
            "a_dfs_trav_p95_ms": round(a_dfs_p95, 5),
            "b_dfs_trav_median_ms": round(b_dfs_med, 5),
            "b_dfs_trav_p95_ms": round(b_dfs_p95, 5),
            "c_dfs_trav_median_ms": round(c_dfs_med, 5),
            "c_dfs_trav_p95_ms": round(c_dfs_p95, 5),
            "a_bfs_e2e_median_ms": round(a_bfs_e2e, 5),
            "b_bfs_e2e_median_ms": round(b_bfs_e2e, 5),
            "c_bfs_e2e_median_ms": round(c_bfs_e2e, 5),
            "a_dfs_e2e_median_ms": round(a_dfs_e2e, 5),
            "b_dfs_e2e_median_ms": round(b_dfs_e2e, 5),
            "c_dfs_e2e_median_ms": round(c_dfs_e2e, 5),
            "bfs_trav_speedup_A_over_B": round(_speedup(a_bfs_med, b_bfs_med), 4),
            "bfs_trav_speedup_A_over_C": round(_speedup(a_bfs_med, c_bfs_med), 4),
            "dfs_trav_speedup_A_over_B": round(_speedup(a_dfs_med, b_dfs_med), 4),
            "dfs_trav_speedup_A_over_C": round(_speedup(a_dfs_med, c_dfs_med), 4),
            "bfs_e2e_speedup_A_over_B": round(_speedup(a_bfs_e2e, b_bfs_e2e), 4),
            "bfs_e2e_speedup_A_over_C": round(_speedup(a_bfs_e2e, c_bfs_e2e), 4),
            "dfs_e2e_speedup_A_over_B": round(_speedup(a_dfs_e2e, b_dfs_e2e), 4),
            "dfs_e2e_speedup_A_over_C": round(_speedup(a_dfs_e2e, c_dfs_e2e), 4),
            "a_mem_kb": a_mem_kb,
            "b_construct_mem_kb": b_construct_mem_kb,
            "b_bfs_mem_kb": b_bfs_mem_kb,
            "c_build_mem_kb": c_build_mem_kb,
            "c_bfs_mem_kb": c_bfs_mem_kb,
            "all_nodes_valid": all_nodes_valid,
            "all_syns_valid": all_syns_valid,
            "no_inactive_b": no_inactive_b,
            "c_matches_b_active": c_matches_b_active,
            "parity_B_vs_C_exact": parity_bc,
            "parity_B_vs_ref_exact": parity_b_ref,
            "missing_rels_from_intent": "|".join(missing_rels_from_intent),
            "missing_gt_nodes_vs_A": "|".join(missing_gt_nodes_vs_a),
        }
        rows.append(row)

    summary = _summarize_rows(rows)
    return rows, summary


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}

    def _med(col: str) -> float:
        return round(statistics.median(float(r[col]) for r in rows), 5)

    def _mean(col: str) -> float:
        return round(statistics.mean(float(r[col]) for r in rows), 5)

    def _p95_col(col: str) -> float:
        return round(_p95([float(r[col]) for r in rows]), 5)

    a_bfs_med = _med("a_bfs_trav_median_ms")
    b_bfs_med = _med("b_bfs_trav_median_ms")
    c_bfs_med = _med("c_bfs_trav_median_ms")
    a_dfs_med = _med("a_dfs_trav_median_ms")
    b_dfs_med = _med("b_dfs_trav_median_ms")
    c_dfs_med = _med("c_dfs_trav_median_ms")
    a_bfs_e2e = _med("a_bfs_e2e_median_ms")
    b_bfs_e2e = _med("b_bfs_e2e_median_ms")
    c_bfs_e2e = _med("c_bfs_e2e_median_ms")
    a_dfs_e2e = _med("a_dfs_e2e_median_ms")
    b_dfs_e2e = _med("b_dfs_e2e_median_ms")
    c_dfs_e2e = _med("c_dfs_e2e_median_ms")

    return {
        "query_count": len(rows),
        "complete_nodes": rows[0]["complete_nodes"],
        "complete_synapse_types": rows[0]["complete_synapse_types"],
        "complete_synapses": rows[0]["complete_synapses"],
        "activated_synapse_types_mean": _mean("activated_synapse_types"),
        "activated_synapse_types_median": _med("activated_synapse_types"),
        "duplicates_eliminated_mean": _mean("duplicates_eliminated_in_union"),
        "active_graph_incident_nodes_mean": _mean("active_graph_incident_nodes"),
        "active_graph_incident_nodes_median": _med("active_graph_incident_nodes"),
        "active_graph_synapses_mean": _mean("active_graph_synapses"),
        "active_graph_synapses_median": _med("active_graph_synapses"),
        "active_node_reduction_pct_mean": _mean("active_node_reduction_pct"),
        "active_node_reduction_pct_median": _med("active_node_reduction_pct"),
        "active_synapse_reduction_pct_mean": _mean("active_synapse_reduction_pct"),
        "active_synapse_reduction_pct_median": _med("active_synapse_reduction_pct"),
        "a_bfs_nodes_mean": _mean("a_bfs_nodes_visited"),
        "b_bfs_nodes_mean": _mean("b_bfs_nodes_visited"),
        "c_bfs_nodes_mean": _mean("c_bfs_nodes_visited"),
        "bfs_traversed_node_reduction_pct_mean": _mean("bfs_traversed_node_reduction_pct"),
        "bfs_traversed_node_reduction_pct_median": _med("bfs_traversed_node_reduction_pct"),
        "a_bfs_edges_mean": _mean("a_bfs_edges_examined"),
        "b_bfs_edges_mean": _mean("b_bfs_edges_examined"),
        "c_bfs_edges_mean": _mean("c_bfs_edges_examined"),
        "b_bfs_unique_edges_mean": _mean("b_bfs_unique_reachable_edges"),
        "bfs_examined_synapse_reduction_pct_mean": _mean("bfs_examined_synapse_reduction_pct"),
        "bfs_examined_synapse_reduction_pct_median": _med("bfs_examined_synapse_reduction_pct"),
        "a_dfs_nodes_mean": _mean("a_dfs_nodes_visited"),
        "b_dfs_nodes_mean": _mean("b_dfs_nodes_visited"),
        "dfs_traversed_node_reduction_pct_mean": _mean("dfs_traversed_node_reduction_pct"),
        "a_dfs_edges_mean": _mean("a_dfs_edges_examined"),
        "b_dfs_edges_mean": _mean("b_dfs_edges_examined"),
        "dfs_examined_synapse_reduction_pct_mean": _mean("dfs_examined_synapse_reduction_pct"),
        "node_resolution_ms_median": _med("node_resolution_ms"),
        "intent_map_retrieval_ms_median": _med("intent_map_retrieval_ms"),
        "synapse_set_union_ms_median": _med("synapse_set_union_ms"),
        "repo_activation_ms_median": _med("repo_activation_ms"),
        "repo_activation_cold_ms_median": _med("repo_activation_cold_ms"),
        "b_graph_construction_ms_median": _med("b_graph_construction_ms"),
        "c_build_ms_median": _med("c_build_ms"),
        "a_bfs_trav_ms_median": a_bfs_med,
        "a_bfs_trav_ms_p95": _p95_col("a_bfs_trav_p95_ms"),
        "b_bfs_trav_ms_median": b_bfs_med,
        "b_bfs_trav_ms_p95": _p95_col("b_bfs_trav_p95_ms"),
        "c_bfs_trav_ms_median": c_bfs_med,
        "c_bfs_trav_ms_p95": _p95_col("c_bfs_trav_p95_ms"),
        "a_dfs_trav_ms_median": a_dfs_med,
        "a_dfs_trav_ms_p95": _p95_col("a_dfs_trav_p95_ms"),
        "b_dfs_trav_ms_median": b_dfs_med,
        "b_dfs_trav_ms_p95": _p95_col("b_dfs_trav_p95_ms"),
        "c_dfs_trav_ms_median": c_dfs_med,
        "c_dfs_trav_ms_p95": _p95_col("c_dfs_trav_p95_ms"),
        "a_bfs_e2e_ms_median": a_bfs_e2e,
        "b_bfs_e2e_ms_median": b_bfs_e2e,
        "c_bfs_e2e_ms_median": c_bfs_e2e,
        "a_dfs_e2e_ms_median": a_dfs_e2e,
        "b_dfs_e2e_ms_median": b_dfs_e2e,
        "c_dfs_e2e_ms_median": c_dfs_e2e,
        "bfs_trav_speedup_A_over_B": round(_speedup(a_bfs_med, b_bfs_med), 4),
        "bfs_trav_speedup_A_over_C": round(_speedup(a_bfs_med, c_bfs_med), 4),
        "dfs_trav_speedup_A_over_B": round(_speedup(a_dfs_med, b_dfs_med), 4),
        "dfs_trav_speedup_A_over_C": round(_speedup(a_dfs_med, c_dfs_med), 4),
        "bfs_e2e_speedup_A_over_B": round(_speedup(a_bfs_e2e, b_bfs_e2e), 4),
        "bfs_e2e_speedup_A_over_C": round(_speedup(a_bfs_e2e, c_bfs_e2e), 4),
        "dfs_e2e_speedup_A_over_B": round(_speedup(a_dfs_e2e, b_dfs_e2e), 4),
        "dfs_e2e_speedup_A_over_C": round(_speedup(a_dfs_e2e, c_dfs_e2e), 4),
        "a_mem_kb_median": _med("a_mem_kb"),
        "b_construct_mem_kb_median": _med("b_construct_mem_kb"),
        "b_bfs_mem_kb_median": _med("b_bfs_mem_kb"),
        "c_build_mem_kb_median": _med("c_build_mem_kb"),
        "c_bfs_mem_kb_median": _med("c_bfs_mem_kb"),
        "all_correctness_passed": all(
            r["all_nodes_valid"]
            and r["all_syns_valid"]
            and r["no_inactive_b"]
            and r["c_matches_b_active"]
            and r["parity_B_vs_C_exact"]
            and r["parity_B_vs_ref_exact"]
            for r in rows
        ),
        "intent_recall_incomplete_queries": sum(
            1 for r in rows if r["missing_rels_from_intent"] or r["missing_gt_nodes_vs_A"]
        ),
    }


def _build_synthetic_scale_benchmark(
    real_node_repo: UniversalNodeRepository,
    real_syn_repos: SynapseRepositoryRegistry,
    dyn_reg: Any,
    intent_map: IntentSynapseMap,
    num_nodes: int,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Separate deterministic scaled dataset preserving observed out-degree & synapse-type distributions."""
    rng = random.Random(seed + num_nodes)

    # Extract exact empirical out-degree & synapse-type distributions from real automotive graph
    real_out_deg: list[int] = []
    out_cnt = Counter()
    stype_cnt = Counter()
    for s in real_syn_repos.all_synapses_iter():
        out_cnt[s.source_id] += 1
        stype_cnt[s.synapse_type] += 1
    for n in real_node_repo.all_nodes():
        real_out_deg.append(out_cnt[n.node_id])

    syn_types_pool = list(stype_cnt.keys())
    syn_type_weights = [stype_cnt[t] for t in syn_types_pool]

    syn_node_repo = UniversalNodeRepository()
    syn_node_repo.bulk_load(
        Node(
            node_id=i,
            core_knowledge=f"Synthetic Entity {i}",
            sub_information="",
            metadata={},
            canonical_name=f"Synthetic_Entity_{i}",
            category="SyntheticComponent",
        )
        for i in range(1, num_nodes + 1)
    )

    syn_repo_mgr = SynapseRepositoryRegistry(dynamic_registry=dyn_reg)
    # Hub nodes (~2% of graph) receive preferential inbound edges so depth-3 BFS branches realistically
    hub_pool = list(range(1, max(20, num_nodes // 50) + 1))

    sid = 1
    all_syns: list[Synapse] = []
    for u in range(1, num_nodes + 1):
        deg = rng.choice(real_out_deg)
        # Boost hub out-degree slightly on the designated hub nodes to avoid trivial disconnected components
        if u in hub_pool and deg < 4:
            deg = 6
        if deg == 0:
            continue
        sampled_types = rng.choices(syn_types_pool, weights=syn_type_weights, k=deg)
        for stype in sampled_types:
            if rng.random() < 0.35:
                v = rng.choice(hub_pool)
            else:
                v = rng.randint(1, num_nodes)
            if v == u:
                v = (u % num_nodes) + 1
            syn = Synapse(
                synapse_id=sid,
                source_id=u,
                dest_id=v,
                synapse_type=stype,
                weight=round(rng.uniform(0.5, 1.0), 3),
            )
            all_syns.append(syn)
            sid += 1

    t_idx0 = time.perf_counter_ns()
    syn_repo_mgr.bulk_load(all_syns, build_indexes=True)
    cold_repo_index_ms = (time.perf_counter_ns() - t_idx0) / 1_000_000.0

    ea = EngineA(syn_node_repo)
    cold_a_build_ms = ea.build_adjacency_list(syn_repo_mgr.all_synapses_iter(), include_reverse=True) / 1_000_000.0
    eb = EngineB(syn_node_repo, syn_repo_mgr, dynamic_registry=dyn_reg)

    # 12 deterministic hub-centered queries spanning diverse single and multi-intent profiles
    intent_profiles = [
        (["DEFINITION"], "Synthetic definition query"),
        (["FUNCTION"], "Synthetic function query"),
        (["COMPOSITION"], "Synthetic composition query"),
        (["CAUSE"], "Synthetic cause query"),
        (["QUANTITY"], "Synthetic quantity query"),
        (["LOCATION"], "Synthetic location query"),
        (["FUNCTION", "PROCESS"], "Synthetic function and process query"),
        (["CAUSE", "EFFECT"], "Synthetic cause and effect query"),
        (["FUNCTION", "RELATIONSHIP"], "Synthetic function and relationship query"),
        (["COMPOSITION", "LOCATION"], "Synthetic composition and location query"),
        (["FUNCTION", "QUANTITY"], "Synthetic function and quantity query"),
        (["PROCESS", "RELATIONSHIP", "CAUSE"], "Synthetic three-intent query"),
    ]
    queries: list[dict[str, Any]] = []
    for idx, (intents, qtxt) in enumerate(intent_profiles, start=1):
        anchor_id = hub_pool[(idx - 1) % len(hub_pool)]
        queries.append({
            "question_id": f"SYN_{num_nodes}_Q{idx:02d}",
            "domain": f"Synthetic_Scale_{num_nodes}",
            "question": qtxt,
            "expected_intents": intents,
            "fixed_start_node_id": anchor_id,
        })

    def _resolve_fixed(spec: dict[str, Any]) -> tuple[int, str, float, float]:
        nid = spec["fixed_start_node_id"]
        med, p95, n = _bench_ns(lambda: syn_node_repo.get_node(nid), warmups=2, reps=5)
        return nid, n.canonical_name, med, p95

    rows, summary = _benchmark_query_workload(
        node_repo=syn_node_repo,
        syn_repos=syn_repo_mgr,
        intent_map=intent_map,
        engine_a=ea,
        engine_b=eb,
        queries=queries,
        resolve_start_fn=_resolve_fixed,
        gt_map=None,
        measure_cold_activation=False,
    )
    return {
        "num_nodes": num_nodes,
        "num_synapses": syn_repo_mgr.total_synapses(),
        "cold_repo_index_build_ms": round(cold_repo_index_ms, 4),
        "cold_system_a_adj_build_ms": round(cold_a_build_ms, 4),
        "summary": summary,
        "rows": rows,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark() -> dict[str, Any]:
    pre_hashes = _take_snapshot_hashes()

    t_load0 = time.perf_counter_ns()
    node_repo, dyn_reg, syn_repos, _, _ = load_ibd_state(STATE_PATH)
    state_load_ms = (time.perf_counter_ns() - t_load0) / 1_000_000.0
    intent_map = _load_intent_map_readonly(dyn_reg)

    # Measure cold repository indexing cost inside a temporary copy so persisted objects aren't cleared
    tmp_cold_reg = SynapseRepositoryRegistry(dynamic_registry=dyn_reg)
    for s in syn_repos.all_synapses_iter():
        tmp_cold_reg.add_synapse(s, update_index=False)
    t_repo_cold0 = time.perf_counter_ns()
    tmp_cold_reg.build_all_indexes()
    cold_all_repo_index_ms = (time.perf_counter_ns() - t_repo_cold0) / 1_000_000.0

    # Measure System A cold complete-graph adjacency build
    engine_a = EngineA(node_repo)
    cold_a_adj_build_ms = engine_a.build_adjacency_list(syn_repos.all_synapses_iter(), include_reverse=True) / 1_000_000.0

    # Measure System C one-time full-graph flat adjacency build (control initialization benchmark)
    all_nonempty_repos = tuple(
        syn_repos.get(st) for st in syn_repos.registered_types() if syn_repos.get(st) is not None and len(syn_repos.get(st)) > 0
    )
    ctrl_full = FlatAdjacencyControl(node_repo)
    t_c_full0 = time.perf_counter_ns()
    ctrl_full.build_from_active_repos(all_nonempty_repos)
    cold_c_full_adj_build_ms = (time.perf_counter_ns() - t_c_full0) / 1_000_000.0

    engine_b = EngineB(node_repo, syn_repos, dynamic_registry=dyn_reg)
    qry_engine = IBDQueryEngine(node_repo, dyn_reg, syn_repos, intent_synapse_map=intent_map)

    eval_questions = json.loads(EVAL_QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    gt_list = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))["ground_truth"]
    gt_map = {g["question_id"]: g for g in gt_list}

    # Shared deterministic entity resolution (no LLM, no benchmark metadata shortcut)
    def _resolve_real_start(spec: dict[str, Any]) -> tuple[int, str, float, float]:
        qtxt = spec["question"]
        med, p95, resolved = _bench_ns(lambda: qry_engine.resolve_query_nodes(qtxt, entities=None, limit=1))
        assert resolved, f"Deterministic resolver failed on {spec['question_id']}: {qtxt}"
        return resolved[0].node_id, resolved[0].canonical_name, med, p95

    real_rows, real_all_summary = _benchmark_query_workload(
        node_repo=node_repo,
        syn_repos=syn_repos,
        intent_map=intent_map,
        engine_a=engine_a,
        engine_b=engine_b,
        queries=eval_questions,
        resolve_start_fn=_resolve_real_start,
        gt_map=gt_map,
        measure_cold_activation=True,
    )

    real_single_summary = _summarize_rows([r for r in real_rows if not r["is_multi_intent"]])
    real_multi_summary = _summarize_rows([r for r in real_rows if r["is_multi_intent"]])

    # Separate domain summaries (real dataset)
    domain_summaries: dict[str, Any] = {}
    for dom in dict.fromkeys(r["domain"] for r in real_rows):
        domain_summaries[dom] = _summarize_rows([r for r in real_rows if r["domain"] == dom])

    # Part 2: Separate deterministic synthetic scaling (keeps real & synthetic strictly isolated)
    synth_10k = _build_synthetic_scale_benchmark(node_repo, syn_repos, dyn_reg, intent_map, num_nodes=10_000)
    synth_50k = _build_synthetic_scale_benchmark(node_repo, syn_repos, dyn_reg, intent_map, num_nodes=50_000)

    post_hashes = _take_snapshot_hashes()
    state_unchanged = pre_hashes == post_hashes
    assert state_unchanged, "Benchmark mutated persistent IBD files!"

    # Build summary CSV rows (Real Overall, Single vs Multi, Per-Domain, Synthetic Separate)
    summary_csv_rows: list[dict[str, Any]] = []
    for name, kind, sum_obj in [
        ("Real_All_45", "real", real_all_summary),
        ("Real_Single_Intent", "real", real_single_summary),
        ("Real_Multi_Intent", "real", real_multi_summary),
        *((f"Domain_{d.replace(' ', '_')}", "real", s) for d, s in domain_summaries.items()),
        ("Synthetic_10k_Nodes", "synthetic_separate", synth_10k["summary"]),
        ("Synthetic_50k_Nodes", "synthetic_separate", synth_50k["summary"]),
    ]:
        summary_csv_rows.append({"slice": name, "dataset_kind": kind, **sum_obj})

    _write_csv(OUT_QUERY_CSV, real_rows)
    _write_csv(OUT_SUMMARY_CSV, summary_csv_rows)

    payload = {
        "benchmark": "IBD Intent-Based Graph Reduction Controlled Evaluation",
        "llm_used": False,
        "random_seed": RANDOM_SEED,
        "max_depth": MAX_DEPTH,
        "warmup_reps": WARMUP_REPS,
        "measured_reps": MEASURED_REPS,
        "bidirectional": True,
        "integrity_validation": {
            "pre_hashes": pre_hashes,
            "post_hashes": post_hashes,
            "state_unchanged_by_queries": state_unchanged,
        },
        "cold_costs_ms": {
            "state_load_ms": round(state_load_ms, 4),
            "repo_index_cold_build_87_types_ms": round(cold_all_repo_index_ms, 4),
            "system_a_cold_adj_build_ms": round(cold_a_adj_build_ms, 4),
            "system_c_one_time_full_adj_build_ms": round(cold_c_full_adj_build_ms, 4),
        },
        "real_dataset_summary": {
            "all_45": real_all_summary,
            "single_intent_22": real_single_summary,
            "multi_intent_23": real_multi_summary,
            "by_domain": domain_summaries,
        },
        "real_query_breakdown": real_rows,
        "synthetic_scaling_separate": {
            "synthetic_10k": synth_10k,
            "synthetic_50k": synth_50k,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    data = run_benchmark()
    ra = data["real_dataset_summary"]["all_45"]
    rs = data["real_dataset_summary"]["single_intent_22"]
    rm = data["real_dataset_summary"]["multi_intent_23"]
    print("=== IBD INTENT-BASED GRAPH REDUCTION BENCHMARK (ZERO LLM) ===")
    print(f"State unchanged: {data['integrity_validation']['state_unchanged_by_queries']}")
    print(f"Cold costs (ms): {data['cold_costs_ms']}")
    print(
        f"Real All (n={ra['query_count']}): active_nodes_red={ra['active_node_reduction_pct_mean']:.2f}%, "
        f"active_syn_red={ra['active_synapse_reduction_pct_mean']:.2f}%, "
        f"vis_node_red={ra['bfs_traversed_node_reduction_pct_mean']:.2f}%, "
        f"exam_syn_red={ra['bfs_examined_synapse_reduction_pct_mean']:.2f}%"
    )
    print(
        f"  BFS median trav (ms): A={ra['a_bfs_trav_ms_median']:.5f}, "
        f"B={ra['b_bfs_trav_ms_median']:.5f}, C={ra['c_bfs_trav_ms_median']:.5f} | "
        f"Speedup A/B={ra['bfs_trav_speedup_A_over_B']}x, A/C={ra['bfs_trav_speedup_A_over_C']}x"
    )
    print(
        f"  DFS median trav (ms): A={ra['a_dfs_trav_ms_median']:.5f}, "
        f"B={ra['b_dfs_trav_ms_median']:.5f}, C={ra['c_dfs_trav_ms_median']:.5f} | "
        f"Speedup A/B={ra['dfs_trav_speedup_A_over_B']}x, A/C={ra['dfs_trav_speedup_A_over_C']}x"
    )
    print(
        f"  Correctness exact parity: {ra['all_correctness_passed']} | "
        f"Intent incomplete queries: {ra['intent_recall_incomplete_queries']}"
    )
    for k in ("synthetic_10k", "synthetic_50k"):
        sobj = data["synthetic_scaling_separate"][k]
        ss = sobj["summary"]
        print(
            f"{k} ({sobj['num_nodes']}n, {sobj['num_synapses']}e): "
            f"active_syn_red={ss['active_synapse_reduction_pct_mean']:.2f}%, "
            f"exam_syn_red={ss['bfs_examined_synapse_reduction_pct_mean']:.2f}%, "
            f"BFS trav (ms) A={ss['a_bfs_trav_ms_median']:.5f}, B={ss['b_bfs_trav_ms_median']:.5f}, C={ss['c_bfs_trav_ms_median']:.5f} | "
            f"Speedup A/B={ss['bfs_trav_speedup_A_over_B']}x, A/C={ss['bfs_trav_speedup_A_over_C']}x | "
            f"parity={ss['all_correctness_passed']}"
        )
