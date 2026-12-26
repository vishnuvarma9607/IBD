"""Benchmark runner for the Intent-Based Dynamic Graph Architecture.

Executes Small (10k), Medium (50k), and Large (100k) datasets across 7 intents
for Engine A (Traditional BFS/DFS), Engine B (Intent-Filtered Virtual Graph),
and Engine C (Intent-Filtered Best-Synapse Selection).

Outputs:
- benchmark_results.csv
- benchmark_results.json
"""

from __future__ import annotations

import csv
import gc
import json
import os
import platform
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any

from graph_arch.correctness import run_correctness_checks
from graph_arch.dataset import (
    BENCHMARK_INTENTS,
    DATASET_SIZES,
    DEFAULT_MAX_DEPTH,
    GeneratedDataset,
    generate_dataset,
)
from graph_arch.engines import EngineA, EngineB, EngineC
from graph_arch.repositories import SynapseRepositoryRegistry
from graph_arch.schema import INTENT_MAPPING, SYNAPSE_TYPES, validate_intent_mappings

SEED = 42
WARMUP_REPS = 2
MEASURED_REPS = 10


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (p in [0, 100])."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return float(s[f])
    return float(s[f] + (k - f) * (s[c] - s[f]))


def ns_to_ms(ns: float) -> float:
    return ns / 1_000_000.0


def measure_structure_memory(dataset: GeneratedDataset) -> dict[str, float]:
    """Measure memory footprint (MB) of index/graph structures via tracemalloc."""
    gc.collect()
    tracemalloc.start()

    # 1. Measure Engine A unified adjacency list memory
    engine_a = EngineA(dataset.node_repo)
    snap0 = tracemalloc.take_snapshot()
    adj_build_ns = engine_a.build_adjacency_list(dataset.raw_synapses)
    snap1 = tracemalloc.take_snapshot()
    adj_diff = snap1.compare_to(snap0, "lineno")
    adj_mem_bytes = sum(max(0, stat.size_diff) for stat in adj_diff)
    engine_a.clear_adjacency_list()
    gc.collect()

    # 2. Measure 67 SynapseRepository forward+reverse index memory (excluding raw_synapses list itself)
    registry = dataset.build_registry(build_indexes=False)
    snap2 = tracemalloc.take_snapshot()
    t0 = time.perf_counter_ns()
    registry.build_all_indexes()
    full_index_build_ns = time.perf_counter_ns() - t0
    snap3 = tracemalloc.take_snapshot()
    idx_diff = snap3.compare_to(snap2, "lineno")
    repo_index_mem_bytes = sum(max(0, stat.size_diff) for stat in idx_diff)

    tracemalloc.stop()
    del registry
    gc.collect()

    return {
        "engine_a_adj_build_ms": round(ns_to_ms(adj_build_ns), 4),
        "engine_a_adj_memory_mb": round(adj_mem_bytes / (1024 * 1024), 4),
        "repo_full_index_build_ms": round(ns_to_ms(full_index_build_ns), 4),
        "repo_index_memory_mb": round(repo_index_mem_bytes / (1024 * 1024), 4),
    }


def measure_query_peak_kb(fn) -> float:
    """Measure peak working memory (KB) allocated during a single query call."""
    gc.collect()
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak / 1024.0, 4)


def run_benchmark_suite() -> dict[str, Any]:
    schema_validation = validate_intent_mappings()
    print(f"Schema validated: {schema_validation['synapse_type_count']} synapse types, "
          f"{schema_validation['intent_count']} intents, all 67 covered={schema_validation['all_67_covered']}")
    if schema_validation["unregistered_mapping_entries"]:
        print(f"Note: INTENT_MAPPING entries outside the 67 canonical types: "
              f"{schema_validation['unregistered_mapping_entries']}")

    results_rows: list[dict[str, Any]] = []
    dataset_summaries: list[dict[str, Any]] = []
    correctness_reports: list[dict[str, Any]] = []
    shallow_1hop_diag: dict[str, Any] = {}

    for ds_name, num_nodes in DATASET_SIZES.items():
        print(f"\n=== Generating {ds_name} dataset ({num_nodes:,} nodes, seed={SEED}) ===")
        t_gen0 = time.perf_counter_ns()
        dataset = generate_dataset(ds_name, num_nodes=num_nodes, seed=SEED, max_depth=DEFAULT_MAX_DEPTH)
        t_gen_ms = ns_to_ms(time.perf_counter_ns() - t_gen0)
        total_edges = len(dataset.raw_synapses)
        covered_types = sum(1 for c in dataset.synapse_type_counts.values() if c > 0)
        print(f"Generated {num_nodes:,} nodes, {total_edges:,} synapses across {covered_types}/67 types "
              f"in {t_gen_ms:.1f} ms | tiers={dataset.tier_counts}")

        # Measure preprocessing / index construction & memory footprints separately
        struct_mem = measure_structure_memory(dataset)
        print(f"Preprocessing: EngineA adj build={struct_mem['engine_a_adj_build_ms']:.2f} ms "
              f"({struct_mem['engine_a_adj_memory_mb']:.2f} MB) | "
              f"67-Repo index build={struct_mem['repo_full_index_build_ms']:.2f} ms "
              f"({struct_mem['repo_index_memory_mb']:.2f} MB)")

        # Build warm structures
        registry = dataset.build_registry(build_indexes=True)
        engine_a = EngineA(dataset.node_repo)
        engine_a.build_adjacency_list(dataset.raw_synapses)
        engine_b = EngineB(dataset.node_repo, registry)
        engine_c = EngineC(dataset.node_repo, registry)

        # Correctness checks
        corr = run_correctness_checks(dataset, registry, engine_a, engine_b, engine_c)
        print(f"Correctness ({ds_name}): all_passed={corr.all_passed}, "
              f"EngineB BFS match={corr.engine_b_bfs_matches_ref}, "
              f"EngineB DFS match={corr.engine_b_dfs_matches_ref}, "
              f"EngineC target hit={corr.engine_c_target_hit_rate*100:.1f}%, "
              f"primary hit={corr.engine_c_primary_hit_rate*100:.1f}%")
        if not corr.all_passed:
            raise RuntimeError(f"Correctness check failed on {ds_name}: {corr}")

        correctness_reports.append({
            "dataset": ds_name,
            "num_nodes": num_nodes,
            "num_synapses": total_edges,
            "all_passed": corr.all_passed,
            "schema_valid": corr.schema_valid,
            "node_isolation_valid": corr.node_isolation_valid,
            "repo_count": corr.repo_count,
            "reverse_index_valid": corr.reverse_index_valid,
            "engine_a_bfs_matches_ref": corr.engine_a_bfs_matches_ref,
            "engine_a_dfs_matches_ref": corr.engine_a_dfs_matches_ref,
            "engine_b_bfs_matches_ref": corr.engine_b_bfs_matches_ref,
            "engine_b_dfs_matches_ref": corr.engine_b_dfs_matches_ref,
            "engine_c_valid_paths": corr.engine_c_valid_paths,
            "engine_c_target_hit_rate": corr.engine_c_target_hit_rate,
            "engine_c_primary_hit_rate": corr.engine_c_primary_hit_rate,
            "per_query": corr.details["per_query"],
        })

        # Measure per-query cold-start & warm benchmarks for each intent query
        for q in dataset.queries:
            # --- COLD-START MEASUREMENTS (1 measured cold-start per engine/intent) ---
            # Engine A cold-start: clear adjacency list, rebuild from raw_synapses + traverse
            gc.collect()
            engine_a_cold = EngineA(dataset.node_repo)
            cold_a_res = engine_a_cold.traverse(
                q.source_node, q.max_depth, mode="bfs", synapses_for_cold_build=dataset.raw_synapses
            )
            del engine_a_cold

            # Engine B cold-start (on-demand indexing of only the activated repositories)
            cold_reg_b = dataset.build_registry(build_indexes=False)
            cold_eng_b = EngineB(dataset.node_repo, cold_reg_b)
            gc.collect()
            cold_b_res = cold_eng_b.traverse(q.source_node, q.intent, q.max_depth, mode="bfs", warm=False)
            del cold_reg_b, cold_eng_b

            # Engine C cold-start (on-demand indexing of only the activated repositories)
            cold_reg_c = dataset.build_registry(build_indexes=False)
            cold_eng_c = EngineC(dataset.node_repo, cold_reg_c)
            gc.collect()
            cold_c_res = cold_eng_c.traverse(q.source_node, q.intent, q.max_depth, warm=False)
            del cold_reg_c, cold_eng_c

            # --- WARM MEASUREMENTS (warmup + 10 measured reps) ---
            for _ in range(WARMUP_REPS):
                engine_a.traverse(q.source_node, q.max_depth, mode="bfs")
                engine_b.traverse(q.source_node, q.intent, q.max_depth, mode="bfs", warm=True)
                engine_c.traverse(q.source_node, q.intent, q.max_depth, warm=True)

            # Measure Engine A (BFS warm)
            a_total_ms: list[float] = []
            a_trav_ms: list[float] = []
            a_last = None
            for _ in range(MEASURED_REPS):
                res = engine_a.traverse(q.source_node, q.max_depth, mode="bfs")
                a_total_ms.append(ns_to_ms(res.total_execution_ns))
                a_trav_ms.append(ns_to_ms(res.traversal_ns))
                a_last = res
            a_query_kb = measure_query_peak_kb(
                lambda: engine_a.traverse(q.source_node, q.max_depth, mode="bfs")
            )

            # Measure Engine A (DFS warm) for baseline completeness
            a_dfs_total_ms: list[float] = []
            a_dfs_last = None
            for _ in range(MEASURED_REPS):
                res = engine_a.traverse(q.source_node, q.max_depth, mode="dfs")
                a_dfs_total_ms.append(ns_to_ms(res.total_execution_ns))
                a_dfs_last = res

            # Measure Engine B (BFS warm)
            b_total_ms: list[float] = []
            b_trav_ms: list[float] = []
            b_intent_ms: list[float] = []
            b_activ_ms: list[float] = []
            b_build_ms: list[float] = []
            b_ret_ms: list[float] = []
            b_last = None
            for _ in range(MEASURED_REPS):
                res = engine_b.traverse(q.source_node, q.intent, q.max_depth, mode="bfs", warm=True)
                b_total_ms.append(ns_to_ms(res.total_execution_ns))
                b_trav_ms.append(ns_to_ms(res.traversal_ns))
                b_intent_ms.append(ns_to_ms(res.intent_resolution_ns))
                b_activ_ms.append(ns_to_ms(res.repo_activation_ns))
                b_build_ms.append(ns_to_ms(res.graph_construction_ns))
                b_ret_ms.append(ns_to_ms(res.candidate_retrieval_ns))
                b_last = res
            b_query_kb = measure_query_peak_kb(
                lambda: engine_b.traverse(q.source_node, q.intent, q.max_depth, mode="bfs", warm=True)
            )

            # Measure Engine C (warm)
            c_total_ms: list[float] = []
            c_trav_ms: list[float] = []
            c_intent_ms: list[float] = []
            c_activ_ms: list[float] = []
            c_ret_ms: list[float] = []
            c_sel_ms: list[float] = []
            c_last = None
            for _ in range(MEASURED_REPS):
                res = engine_c.traverse(q.source_node, q.intent, q.max_depth, warm=True)
                c_total_ms.append(ns_to_ms(res.total_execution_ns))
                c_trav_ms.append(ns_to_ms(res.traversal_ns))
                c_intent_ms.append(ns_to_ms(res.intent_resolution_ns))
                c_activ_ms.append(ns_to_ms(res.repo_activation_ns))
                c_ret_ms.append(ns_to_ms(res.candidate_retrieval_ns))
                c_sel_ms.append(ns_to_ms(res.synapse_selection_ns))
                c_last = res
            c_query_kb = measure_query_peak_kb(
                lambda: engine_c.traverse(q.source_node, q.intent, q.max_depth, warm=True)
            )

            assert a_last is not None and a_dfs_last is not None and b_last is not None and c_last is not None
            c_path_set = set(c_last.path_nodes)
            c_target_hit = int(bool(c_path_set & q.expected_targets))
            c_primary_hit = int(q.primary_target in c_path_set)

            # Record structured rows for CSV/JSON
            common = {
                "dataset": ds_name,
                "num_nodes": num_nodes,
                "num_synapses": total_edges,
                "intent": q.intent,
                "source_node": q.source_node,
                "max_depth": q.max_depth,
            }

            results_rows.append({
                **common,
                "engine": "EngineA_BFS",
                "warm_median_ms": round(statistics.median(a_total_ms), 6),
                "warm_p95_ms": round(percentile(a_total_ms, 95), 6),
                "cold_start_ms": round(ns_to_ms(cold_a_res.total_execution_ns), 4),
                "cold_preprocessing_ms": round(ns_to_ms(cold_a_res.preprocessing_ns), 4),
                "intent_resolution_ms": 0.0,
                "repo_activation_ms": 0.0,
                "graph_construction_ms": 0.0,
                "candidate_retrieval_ms": 0.0,
                "synapse_selection_ms": 0.0,
                "traversal_median_ms": round(statistics.median(a_trav_ms), 6),
                "nodes_visited": a_last.nodes_visited,
                "edges_examined": a_last.edges_examined,
                "candidates_evaluated": a_last.edges_examined,
                "edges_followed": len(a_last.traversed_edges),
                "active_repo_count": 67,
                "active_synapse_count": total_edges,
                "structure_memory_mb": struct_mem["engine_a_adj_memory_mb"],
                "query_peak_memory_kb": a_query_kb,
                "target_hit": int(q.expected_targets.issubset(a_last.visited_nodes)),
                "primary_target_hit": int(q.primary_target in a_last.visited_nodes),
            })

            results_rows.append({
                **common,
                "engine": "EngineA_DFS",
                "warm_median_ms": round(statistics.median(a_dfs_total_ms), 6),
                "warm_p95_ms": round(percentile(a_dfs_total_ms, 95), 6),
                "cold_start_ms": round(ns_to_ms(cold_a_res.total_execution_ns), 4),
                "cold_preprocessing_ms": round(ns_to_ms(cold_a_res.preprocessing_ns), 4),
                "intent_resolution_ms": 0.0,
                "repo_activation_ms": 0.0,
                "graph_construction_ms": 0.0,
                "candidate_retrieval_ms": 0.0,
                "synapse_selection_ms": 0.0,
                "traversal_median_ms": round(statistics.median(a_dfs_total_ms), 6),
                "nodes_visited": a_dfs_last.nodes_visited,
                "edges_examined": a_dfs_last.edges_examined,
                "candidates_evaluated": a_dfs_last.edges_examined,
                "edges_followed": len(a_dfs_last.traversed_edges),
                "active_repo_count": 67,
                "active_synapse_count": total_edges,
                "structure_memory_mb": struct_mem["engine_a_adj_memory_mb"],
                "query_peak_memory_kb": a_query_kb,
                "target_hit": int(q.expected_targets.issubset(a_dfs_last.visited_nodes)),
                "primary_target_hit": int(q.primary_target in a_dfs_last.visited_nodes),
            })

            results_rows.append({
                **common,
                "engine": "EngineB_BFS",
                "warm_median_ms": round(statistics.median(b_total_ms), 6),
                "warm_p95_ms": round(percentile(b_total_ms, 95), 6),
                "cold_start_ms": round(ns_to_ms(cold_b_res.total_execution_ns), 4),
                "cold_preprocessing_ms": round(ns_to_ms(cold_b_res.repo_activation_ns), 4),
                "intent_resolution_ms": round(statistics.median(b_intent_ms), 6),
                "repo_activation_ms": round(statistics.median(b_activ_ms), 6),
                "graph_construction_ms": round(statistics.median(b_build_ms), 6),
                "candidate_retrieval_ms": round(statistics.median(b_ret_ms), 6),
                "synapse_selection_ms": 0.0,
                "traversal_median_ms": round(statistics.median(b_trav_ms), 6),
                "nodes_visited": b_last.nodes_visited,
                "edges_examined": b_last.edges_examined,
                "candidates_evaluated": b_last.candidate_outgoing_synapses,
                "edges_followed": len(b_last.traversed_edges),
                "active_repo_count": b_last.active_repo_count,
                "active_synapse_count": b_last.active_synapse_count,
                "structure_memory_mb": struct_mem["repo_index_memory_mb"],
                "query_peak_memory_kb": b_query_kb,
                "target_hit": int(q.expected_targets.issubset(b_last.visited_nodes)),
                "primary_target_hit": int(q.primary_target in b_last.visited_nodes),
            })

            results_rows.append({
                **common,
                "engine": "EngineC",
                "warm_median_ms": round(statistics.median(c_total_ms), 6),
                "warm_p95_ms": round(percentile(c_total_ms, 95), 6),
                "cold_start_ms": round(ns_to_ms(cold_c_res.total_execution_ns), 4),
                "cold_preprocessing_ms": round(ns_to_ms(cold_c_res.repo_activation_ns), 4),
                "intent_resolution_ms": round(statistics.median(c_intent_ms), 6),
                "repo_activation_ms": round(statistics.median(c_activ_ms), 6),
                "graph_construction_ms": 0.0,
                "candidate_retrieval_ms": round(statistics.median(c_ret_ms), 6),
                "synapse_selection_ms": round(statistics.median(c_sel_ms), 6),
                "traversal_median_ms": round(statistics.median(c_trav_ms), 6),
                "nodes_visited": c_last.nodes_visited,
                "edges_examined": c_last.candidates_evaluated,
                "candidates_evaluated": c_last.candidates_evaluated,
                "edges_followed": c_last.synapses_selected,
                "active_repo_count": c_last.active_repo_count,
                "active_synapse_count": b_last.active_synapse_count,
                "structure_memory_mb": struct_mem["repo_index_memory_mb"],
                "query_peak_memory_kb": c_query_kb,
                "target_hit": c_target_hit,
                "primary_target_hit": c_primary_hit,
            })

        dataset_summaries.append({
            "dataset": ds_name,
            "num_nodes": num_nodes,
            "num_synapses": total_edges,
            "dataset_generation_ms": round(t_gen_ms, 2),
            "tier_counts": dataset.tier_counts,
            "covered_synapse_types": covered_types,
            "preprocessing": struct_mem,
        })

        # Diagnostic check for shallow 1-hop lookup (max_depth=1) on Large dataset
        if ds_name == "Large":
            q0 = dataset.queries[0]
            a_1hop: list[float] = []
            b_1hop: list[float] = []
            c_1hop: list[float] = []
            for _ in range(WARMUP_REPS):
                engine_a.traverse(q0.source_node, 1, mode="bfs")
                engine_b.traverse(q0.source_node, q0.intent, 1, mode="bfs", warm=True)
                engine_c.traverse(q0.source_node, q0.intent, 1, warm=True)
            for _ in range(MEASURED_REPS):
                a_1hop.append(ns_to_ms(engine_a.traverse(q0.source_node, 1, mode="bfs").total_execution_ns))
                b_1hop.append(ns_to_ms(engine_b.traverse(q0.source_node, q0.intent, 1, mode="bfs", warm=True).total_execution_ns))
                c_1hop.append(ns_to_ms(engine_c.traverse(q0.source_node, q0.intent, 1, warm=True).total_execution_ns))
            shallow_1hop_diag = {
                "dataset": ds_name,
                "intent": q0.intent,
                "source_node": q0.source_node,
                "max_depth": 1,
                "EngineA_BFS_median_ms": round(statistics.median(a_1hop), 6),
                "EngineB_BFS_median_ms": round(statistics.median(b_1hop), 6),
                "EngineC_median_ms": round(statistics.median(c_1hop), 6),
            }

        # Clean up large dataset before next size
        del engine_a, engine_b, engine_c, registry, dataset
        gc.collect()

    # Compute aggregated comparisons per dataset size (Engine B vs A_BFS, Engine C vs A_BFS)
    aggregates: list[dict[str, Any]] = []
    for ds_name in DATASET_SIZES:
        ds_rows = [r for r in results_rows if r["dataset"] == ds_name]
        by_eng: dict[str, list[dict[str, Any]]] = {}
        for r in ds_rows:
            by_eng.setdefault(r["engine"], []).append(r)

        a_rows = by_eng["EngineA_BFS"]
        b_rows = by_eng["EngineB_BFS"]
        c_rows = by_eng["EngineC"]

        a_med = statistics.median([r["warm_median_ms"] for r in a_rows])
        a_p95 = statistics.median([r["warm_p95_ms"] for r in a_rows])
        a_cold = statistics.median([r["cold_start_ms"] for r in a_rows])
        a_nodes = statistics.mean([r["nodes_visited"] for r in a_rows])
        a_edges = statistics.mean([r["edges_examined"] for r in a_rows])
        a_mem_kb = statistics.median([r["query_peak_memory_kb"] for r in a_rows])

        b_med = statistics.median([r["warm_median_ms"] for r in b_rows])
        b_p95 = statistics.median([r["warm_p95_ms"] for r in b_rows])
        b_cold = statistics.median([r["cold_start_ms"] for r in b_rows])
        b_nodes = statistics.mean([r["nodes_visited"] for r in b_rows])
        b_edges = statistics.mean([r["edges_examined"] for r in b_rows])
        b_mem_kb = statistics.median([r["query_peak_memory_kb"] for r in b_rows])

        c_med = statistics.median([r["warm_median_ms"] for r in c_rows])
        c_p95 = statistics.median([r["warm_p95_ms"] for r in c_rows])
        c_cold = statistics.median([r["cold_start_ms"] for r in c_rows])
        c_nodes = statistics.mean([r["nodes_visited"] for r in c_rows])
        c_cands = statistics.mean([r["candidates_evaluated"] for r in c_rows])
        c_followed = statistics.mean([r["edges_followed"] for r in c_rows])
        c_mem_kb = statistics.median([r["query_peak_memory_kb"] for r in c_rows])
        c_cov = statistics.mean([r["target_hit"] for r in c_rows])
        c_prim_cov = statistics.mean([r["primary_target_hit"] for r in c_rows])

        aggregates.append({
            "dataset": ds_name,
            "EngineA_BFS": {
                "median_ms": round(a_med, 4),
                "p95_ms": round(a_p95, 4),
                "cold_start_ms": round(a_cold, 4),
                "avg_nodes_visited": round(a_nodes, 2),
                "avg_edges_examined": round(a_edges, 2),
                "query_peak_memory_kb": round(a_mem_kb, 2),
                "structure_memory_mb": a_rows[0]["structure_memory_mb"],
            },
            "EngineB_BFS": {
                "median_ms": round(b_med, 4),
                "p95_ms": round(b_p95, 4),
                "cold_start_ms": round(b_cold, 4),
                "avg_nodes_visited": round(b_nodes, 2),
                "avg_edges_examined": round(b_edges, 2),
                "query_peak_memory_kb": round(b_mem_kb, 2),
                "structure_memory_mb": b_rows[0]["structure_memory_mb"],
                "speedup_vs_A": round(a_med / b_med, 2) if b_med > 0 else 0.0,
                "time_reduction_pct_vs_A": round(((a_med - b_med) / a_med) * 100.0, 2),
                "edge_reduction_pct_vs_A": round(((a_edges - b_edges) / a_edges) * 100.0, 2),
                "cold_speedup_vs_A": round(a_cold / b_cold, 2) if b_cold > 0 else 0.0,
            },
            "EngineC": {
                "median_ms": round(c_med, 4),
                "p95_ms": round(c_p95, 4),
                "cold_start_ms": round(c_cold, 4),
                "avg_nodes_visited": round(c_nodes, 2),
                "avg_candidates_evaluated": round(c_cands, 2),
                "avg_edges_followed": round(c_followed, 2),
                "query_peak_memory_kb": round(c_mem_kb, 2),
                "structure_memory_mb": c_rows[0]["structure_memory_mb"],
                "target_coverage_pct": round(c_cov * 100.0, 2),
                "primary_target_coverage_pct": round(c_prim_cov * 100.0, 2),
                "speedup_vs_A": round(a_med / c_med, 2) if c_med > 0 else 0.0,
                "time_reduction_pct_vs_A": round(((a_med - c_med) / a_med) * 100.0, 2),
                "candidates_reduction_pct_vs_A": round(((a_edges - c_cands) / a_edges) * 100.0, 2),
                "followed_edge_reduction_pct_vs_A": round(((a_edges - c_followed) / a_edges) * 100.0, 2),
                "cold_speedup_vs_A": round(a_cold / c_cold, 2) if c_cold > 0 else 0.0,
            },
        })

    return {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "seed": SEED,
            "warmup_reps": WARMUP_REPS,
            "measured_reps": MEASURED_REPS,
            "max_depth": DEFAULT_MAX_DEPTH,
            "intents_benchmarked": list(BENCHMARK_INTENTS),
        },
        "schema_validation": schema_validation,
        "dataset_summaries": dataset_summaries,
        "correctness": correctness_reports,
        "aggregates": aggregates,
        "shallow_1hop_diagnostic": shallow_1hop_diag,
        "per_query_results": results_rows,
    }


def save_outputs(output: dict[str, Any], out_dir: Path) -> None:
    json_path = out_dir / "benchmark_results.json"
    csv_path = out_dir / "benchmark_results.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    rows = output["per_query_results"]
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nSaved {json_path} and {csv_path}")


if __name__ == "__main__":
    out_directory = Path(__file__).resolve().parent
    data = run_benchmark_suite()
    save_outputs(data, out_directory)

    print("\n=== AGGREGATED BENCHMARK SUMMARY ===")
    for agg in data["aggregates"]:
        print(f"\n[{agg['dataset']}]")
        a = agg["EngineA_BFS"]
        b = agg["EngineB_BFS"]
        c = agg["EngineC"]
        print(
            f"  Engine A (BFS): median={a['median_ms']:.4f} ms | p95={a['p95_ms']:.4f} ms | "
            f"cold={a['cold_start_ms']:.2f} ms | nodes={a['avg_nodes_visited']} | "
            f"edges={a['avg_edges_examined']} | struct_mem={a['structure_memory_mb']} MB | "
            f"query_mem={a['query_peak_memory_kb']} KB"
        )
        print(
            f"  Engine B (BFS): median={b['median_ms']:.4f} ms | p95={b['p95_ms']:.4f} ms | "
            f"cold={b['cold_start_ms']:.2f} ms | nodes={b['avg_nodes_visited']} | "
            f"edges={b['avg_edges_examined']} | speedup={b['speedup_vs_A']}x "
            f"(-{b['time_reduction_pct_vs_A']}% time, -{b['edge_reduction_pct_vs_A']}% edges) | "
            f"struct_mem={b['structure_memory_mb']} MB | query_mem={b['query_peak_memory_kb']} KB"
        )
        print(
            f"  Engine C (Path): median={c['median_ms']:.4f} ms | p95={c['p95_ms']:.4f} ms | "
            f"cold={c['cold_start_ms']:.2f} ms | nodes={c['avg_nodes_visited']} | "
            f"cands={c['avg_candidates_evaluated']} | followed={c['avg_edges_followed']} | "
            f"cov={c['target_coverage_pct']}% | speedup={c['speedup_vs_A']}x "
            f"(-{c['time_reduction_pct_vs_A']}% time, -{c['candidates_reduction_pct_vs_A']}% cands) | "
            f"struct_mem={c['structure_memory_mb']} MB | query_mem={c['query_peak_memory_kb']} KB"
        )
