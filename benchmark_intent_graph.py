"""Controlled benchmark comparing Engine A (complete graph BFS/DFS) vs
Engine B (IntentClassifier -> IntentSynapseMap set union -> VirtualGraphView -> BFS/DFS)
on the existing Automotive Engineering IBD dataset.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import statistics
import time
import tracemalloc
from typing import Any

from graph_arch.engines import EngineA, EngineB, VirtualGraphView
from graph_arch.intent_classifier import IntentClassifier
from graph_arch.intent_synapse_map import IntentSynapseMap
from graph_arch.local_ai import LocalSynapseAI
from graph_arch.query import IBDQueryEngine, load_ibd_state
from graph_arch.synapse_memory import SynapseMemory

BASE_DIR = Path(__file__).resolve().parent
STATE_PATH = BASE_DIR / ".ibd_state.json"
MEM_PATH = BASE_DIR / ".ibd_synapse_memory.json"
IMAP_PATH = BASE_DIR / ".ibd_intent_synapse_map.json"
OUT_JSON = BASE_DIR / "intent_graph_benchmark.json"

TEST_QUERIES: tuple[dict[str, Any], ...] = (
    {
        "id": "Q1_Definition",
        "query": "What is an internal combustion engine?",
        "expected_terms": ("Propulsion System", "Internal Combustion Engine"),
    },
    {
        "id": "Q2_Crankshaft_Function",
        "query": "What is the function of a crankshaft?",
        "expected_terms": ("Crankshaft", "reciprocating motion to rotational motion conversion"),
    },
    {
        "id": "Q3_Cooling_Process",
        "query": "How does the cooling system cool the engine block?",
        "expected_terms": ("Cooling System", "Radiator", "Engine Coolant", "Engine Block"),
    },
    {
        "id": "Q4_Overheating_Causes",
        "query": "What causes engine overheating and how can it be prevented?",
        "expected_terms": ("Engine Overheating", "Coolant Leak", "Thermostat Failure", "Faulty Water Pump"),
    },
    {
        "id": "Q5_Braking_Comparison",
        "query": "Compare hydraulic braking system and regenerative braking system.",
        "expected_terms": ("Hydraulic Braking System", "Brake Caliper"),
    },
    {
        "id": "Q6_Component_Relationship",
        "query": "How does a connecting rod relate to the crankshaft?",
        "expected_terms": ("connecting rod", "Crankshaft", "Pistons", "Transmission"),
    },
)

MAX_DEPTH = 3
TRAVERSAL_REPS = 10


def _measure_peak_kb(fn) -> float:
    gc.collect()
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak / 1024.0, 3)


def run_controlled_benchmark() -> dict[str, Any]:
    node_repo, dyn_reg, syn_repos, _, _ = load_ibd_state(STATE_PATH)
    syn_mem = SynapseMemory(registry=dyn_reg, storage_path=MEM_PATH)
    intent_map = IntentSynapseMap(registry=dyn_reg, storage_path=IMAP_PATH)
    local_ai = LocalSynapseAI(synapse_memory=syn_mem)
    classifier = IntentClassifier(local_ai=local_ai)
    qry_engine = IBDQueryEngine(
        node_repo,
        dyn_reg,
        syn_repos,
        intent_synapse_map=intent_map,
        intent_classifier=classifier,
    )

    # Pre-build Engine A full-graph baseline (bidirectional so both incoming+outgoing match)
    engine_a = EngineA(node_repo)
    engine_a_build_ns = engine_a.build_adjacency_list(
        syn_repos.all_synapses_iter(), include_reverse=True
    )
    engine_b = EngineB(node_repo, syn_repos, dynamic_registry=dyn_reg)

    rows: list[dict[str, Any]] = []

    try:
        # Warm up MLX model once so JIT compile doesn't skew Q1
        _ = classifier.classify_query("What is a piston?")

        for spec in TEST_QUERIES:
            q = spec["query"]

            # 1. Local AI Intent Classification
            cls_res = classifier.classify_query(q)
            intents = cls_res.all_intents

            # 2. Synapse Set Retrieval & Set Union
            t_ret0 = time.perf_counter_ns()
            per_intent = {i: intent_map.get_synapse_ids(i) for i in intents}
            ret_ms = (time.perf_counter_ns() - t_ret0) / 1_000_000.0

            t_u0 = time.perf_counter_ns()
            active_set = intent_map.union_for_intents(intents)
            union_ms = (time.perf_counter_ns() - t_u0) / 1_000_000.0

            # 3. Node Retrieval
            t_n0 = time.perf_counter_ns()
            anchors = qry_engine.resolve_query_nodes(q, entities=cls_res.entities, limit=2)
            node_ret_ms = (time.perf_counter_ns() - t_n0) / 1_000_000.0
            assert anchors, f"Failed to resolve start node for query: {q}"
            start_node = anchors[0].node_id

            # 4. Virtual Active Graph Construction
            t_g0 = time.perf_counter_ns()
            active_repos = syn_repos.activate(active_set.synapse_names)
            active_nodes_set = {start_node}
            for repo in active_repos:
                for s in repo.get_outgoing(start_node):
                    active_nodes_set.add(s.dest_id)
                for s in repo.get_incoming(start_node):
                    active_nodes_set.add(s.source_id)
            view = VirtualGraphView(node_repo, active_repos, active_node_ids=frozenset(active_nodes_set))
            graph_const_ms = (time.perf_counter_ns() - t_g0) / 1_000_000.0

            # 5. Traversal Benchmarks (BFS vs BFS, DFS vs DFS)
            a_bfs_times: list[float] = []
            a_dfs_times: list[float] = []
            b_bfs_times: list[float] = []
            b_dfs_times: list[float] = []

            # Warmup traversal
            engine_a.traverse(start_node, MAX_DEPTH, mode="bfs", bidirectional=True)
            engine_a.traverse(start_node, MAX_DEPTH, mode="dfs", bidirectional=True)
            engine_b.traverse(start_node, intents, MAX_DEPTH, mode="bfs", bidirectional=True, precomputed_view=view)
            engine_b.traverse(start_node, intents, MAX_DEPTH, mode="dfs", bidirectional=True, precomputed_view=view)

            res_a_bfs = res_a_dfs = res_b_bfs = res_b_dfs = None
            for _ in range(TRAVERSAL_REPS):
                res_a_bfs = engine_a.traverse(start_node, MAX_DEPTH, mode="bfs", bidirectional=True)
                a_bfs_times.append(res_a_bfs.traversal_ns / 1_000_000.0)

                res_a_dfs = engine_a.traverse(start_node, MAX_DEPTH, mode="dfs", bidirectional=True)
                a_dfs_times.append(res_a_dfs.traversal_ns / 1_000_000.0)

                res_b_bfs = engine_b.traverse(
                    start_node, intents, MAX_DEPTH, mode="bfs", bidirectional=True, precomputed_view=view
                )
                b_bfs_times.append(res_b_bfs.traversal_ns / 1_000_000.0)

                res_b_dfs = engine_b.traverse(
                    start_node, intents, MAX_DEPTH, mode="dfs", bidirectional=True, precomputed_view=view
                )
                b_dfs_times.append(res_b_dfs.traversal_ns / 1_000_000.0)

            assert res_a_bfs and res_a_dfs and res_b_bfs and res_b_dfs

            mem_a_bfs_kb = _measure_peak_kb(
                lambda: engine_a.traverse(start_node, MAX_DEPTH, mode="bfs", bidirectional=True)
            )
            mem_b_bfs_kb = _measure_peak_kb(
                lambda: engine_b.traverse(
                    start_node, intents, MAX_DEPTH, mode="bfs", bidirectional=True, precomputed_view=view
                )
            )

            # Check answer coverage (expected terms present in visited nodes)
            visited_names_b_bfs = {
                node_repo.get_node(nid).canonical_name.lower()
                for nid in res_b_bfs.visited_nodes
                if node_repo.get_node(nid) is not None
            }
            visited_names_a_bfs = {
                node_repo.get_node(nid).canonical_name.lower()
                for nid in res_a_bfs.visited_nodes
                if node_repo.get_node(nid) is not None
            }
            expected_low = [t.lower() for t in spec["expected_terms"]]
            cov_b = sum(
                1 for t in expected_low if any(t in vn or vn in t for vn in visited_names_b_bfs)
            ) / len(expected_low)
            cov_a = sum(
                1 for t in expected_low if any(t in vn or vn in t for vn in visited_names_a_bfs)
            ) / len(expected_low)

            b_bfs_trav_med = statistics.median(b_bfs_times)
            b_dfs_trav_med = statistics.median(b_dfs_times)
            a_bfs_trav_med = statistics.median(a_bfs_times)
            a_dfs_trav_med = statistics.median(a_dfs_times)
            overhead_ms = cls_res.classification_ms + ret_ms + union_ms + node_ret_ms + graph_const_ms

            rows.append({
                "id": spec["id"],
                "query": q,
                "start_node_id": start_node,
                "start_node_name": anchors[0].canonical_name,
                "classified_intents": intents,
                "confidence": cls_res.confidence,
                "fallback_used": cls_res.fallback_used,
                "per_intent_set_sizes": {k: len(v) for k, v in per_intent.items()},
                "active_synapse_count": len(active_repos),
                "duplicates_eliminated_in_union": active_set.duplicates_eliminated,
                "timings_ms": {
                    "intent_classification_ms": round(cls_res.classification_ms, 3),
                    "synapse_set_retrieval_ms": round(ret_ms, 5),
                    "set_union_ms": round(union_ms, 5),
                    "node_retrieval_ms": round(node_ret_ms, 5),
                    "graph_construction_ms": round(graph_const_ms, 5),
                    "non_traversal_overhead_ms": round(overhead_ms, 3),
                    "engine_b_bfs_traversal_ms": round(b_bfs_trav_med, 5),
                    "engine_b_dfs_traversal_ms": round(b_dfs_trav_med, 5),
                    "engine_b_bfs_total_latency_ms": round(overhead_ms + b_bfs_trav_med, 3),
                    "engine_b_dfs_total_latency_ms": round(overhead_ms + b_dfs_trav_med, 3),
                    "engine_a_bfs_traversal_ms": round(a_bfs_trav_med, 5),
                    "engine_a_dfs_traversal_ms": round(a_dfs_trav_med, 5),
                },
                "bfs_comparison": {
                    "engine_a_nodes_visited": res_a_bfs.nodes_visited,
                    "engine_b_nodes_visited": res_b_bfs.nodes_visited,
                    "engine_a_edges_examined": res_a_bfs.edges_examined,
                    "engine_b_edges_examined": res_b_bfs.edges_examined,
                    "edge_reduction_pct": round(
                        ((res_a_bfs.edges_examined - res_b_bfs.edges_examined) / max(1, res_a_bfs.edges_examined)) * 100.0,
                        2,
                    ),
                    "traversal_only_speedup": round(a_bfs_trav_med / b_bfs_trav_med, 2) if b_bfs_trav_med > 0 else 0.0,
                    "end_to_end_ratio_B_over_A": round((overhead_ms + b_bfs_trav_med) / max(1e-6, a_bfs_trav_med), 1),
                    "engine_a_memory_kb": mem_a_bfs_kb,
                    "engine_b_memory_kb": mem_b_bfs_kb,
                    "engine_a_coverage_pct": round(cov_a * 100.0, 1),
                    "engine_b_coverage_pct": round(cov_b * 100.0, 1),
                },
                "dfs_comparison": {
                    "engine_a_nodes_visited": res_a_dfs.nodes_visited,
                    "engine_b_nodes_visited": res_b_dfs.nodes_visited,
                    "engine_a_edges_examined": res_a_dfs.edges_examined,
                    "engine_b_edges_examined": res_b_dfs.edges_examined,
                    "edge_reduction_pct": round(
                        ((res_a_dfs.edges_examined - res_b_dfs.edges_examined) / max(1, res_a_dfs.edges_examined)) * 100.0,
                        2,
                    ),
                    "traversal_only_speedup": round(a_dfs_trav_med / b_dfs_trav_med, 2) if b_dfs_trav_med > 0 else 0.0,
                },
            })
    finally:
        local_ai.close()

    output = {
        "dataset": {
            "nodes": len(node_repo),
            "synapse_types": len(dyn_reg),
            "synapses": syn_repos.total_synapses(),
            "max_depth": MAX_DEPTH,
            "traversal_reps": TRAVERSAL_REPS,
            "bidirectional": True,
            "engine_a_adj_build_ms": round(engine_a_build_ns / 1_000_000.0, 4),
        },
        "results": rows,
    }
    OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    data = run_controlled_benchmark()
    ds = data["dataset"]
    print(f"=== CONTROLLED INTENT-GRAPH BENCHMARK ({ds['nodes']} nodes, {ds['synapses']} synapses, depth={ds['max_depth']}) ===")
    for r in data["results"]:
        t = r["timings_ms"]
        b = r["bfs_comparison"]
        d = r["dfs_comparison"]
        print(
            f"\n[{r['id']}] intents={r['classified_intents']} (conf={r['confidence']}) | "
            f"active_synapses={r['active_synapse_count']} (deduped={r['duplicates_eliminated_in_union']})"
        )
        print(
            f"  Overhead: classify={t['intent_classification_ms']} ms | set_ret={t['synapse_set_retrieval_ms']} ms | "
            f"union={t['set_union_ms']} ms | node_ret={t['node_retrieval_ms']} ms | view={t['graph_construction_ms']} ms"
        )
        print(
            f"  BFS: A={t['engine_a_bfs_traversal_ms']:.4f}ms ({b['engine_a_nodes_visited']}n, {b['engine_a_edges_examined']}e) "
            f"vs B_trav={t['engine_b_bfs_traversal_ms']:.4f}ms ({b['engine_b_nodes_visited']}n, {b['engine_b_edges_examined']}e, "
            f"-{b['edge_reduction_pct']}% edges, {b['traversal_only_speedup']}x trav-only) | "
            f"B_total={t['engine_b_bfs_total_latency_ms']:.2f}ms | cov_B={b['engine_b_coverage_pct']}% | mem A={b['engine_a_memory_kb']}KB B={b['engine_b_memory_kb']}KB"
        )
        print(
            f"  DFS: A={t['engine_a_dfs_traversal_ms']:.4f}ms ({d['engine_a_nodes_visited']}n, {d['engine_a_edges_examined']}e) "
            f"vs B_trav={t['engine_b_dfs_traversal_ms']:.4f}ms ({d['engine_b_nodes_visited']}n, {d['engine_b_edges_examined']}e, "
            f"-{d['edge_reduction_pct']}% edges, {d['traversal_only_speedup']}x trav-only)"
        )
