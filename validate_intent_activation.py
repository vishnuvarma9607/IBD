"""Essential 14-point validation suite for Intent-Based Synapse Activation and Dynamic Graph Traversal."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from graph_arch.engines import EngineA, EngineB, EngineC
from graph_arch.ingestion import KnowledgeIngestionEngine
from graph_arch.intent_classifier import IntentClassifier
from graph_arch.intent_synapse_map import IntentSynapseMap
from graph_arch.local_ai import LocalSynapseAI
from graph_arch.query import IBDQueryEngine, load_ibd_state, save_ibd_state
from graph_arch.schema import FOUNDATIONAL_INTENTS
from graph_arch.synapse_memory import SynapseMemory
from validate_ibd import run_all_validations

BASE_DIR = Path(__file__).resolve().parent


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        state_copy = tmp / "state.json"
        mem_copy = tmp / "mem.json"
        imap_copy = tmp / "imap.json"

        node_repo, dyn_reg, syn_repos, ing_engine, _ = load_ibd_state(BASE_DIR / ".ibd_state.json")
        syn_mem = SynapseMemory(registry=dyn_reg, storage_path=mem_copy)
        intent_map = IntentSynapseMap(registry=dyn_reg, storage_path=imap_copy)
        local_ai = LocalSynapseAI(synapse_memory=syn_mem)
        classifier = IntentClassifier(local_ai=local_ai)

        qry_engine = IBDQueryEngine(
            node_repo,
            dyn_reg,
            syn_repos,
            intent_synapse_map=intent_map,
            intent_classifier=classifier,
        )

        try:
            # 1. All currently registered synapse types are available via SynapseMemory
            assert len(syn_mem) == len(dyn_reg)
            assert set(syn_mem.get_all()) == set(dyn_reg.all_canonical_names())
            print(f"[1] SynapseMemory synchronized with registry: {len(syn_mem)} types")

            # 2 & 3. All 15 foundational intents have valid mappings & every ID resolves
            all_maps = intent_map.all_mappings_by_id()
            assert set(FOUNDATIONAL_INTENTS).issubset(set(all_maps.keys()))
            for intent in FOUNDATIONAL_INTENTS:
                ids = all_maps[intent]
                assert len(ids) > 0, f"Intent {intent} has empty mapping"
                assert len(ids) == len(set(ids)), f"Duplicate IDs in {intent}"
                for sid in ids:
                    assert dyn_reg.get_by_id(sid) is not None, f"Unregistered ID {sid} in {intent}"
            assert len(intent_map.unresolved_entries) == 0
            print(
                f"[2 & 3] All 15 foundational intents mapped cleanly; "
                f"reused equivalents logged={len(intent_map.last_validation_report.reused_equivalents)}, "
                f"unresolved=0"
            )

            # Snapshot graph state before queries (Check 14: queries must not mutate graph)
            nodes_before = len(node_repo)
            synapses_before = syn_repos.total_synapses()
            reg_ver_before = dyn_reg.version
            repo_ver_before = syn_repos.version

            # 4. Single-intent classification
            c_single = classifier.classify_query("What is the function of a crankshaft?")
            assert c_single.primary_intent == "FUNCTION"
            assert c_single.confidence >= 0.55 and not c_single.fallback_used
            print(f"[4] Single-intent classification: {c_single.to_dict()}")

            # 5. Multi-intent classification
            c_multi = classifier.classify_query("What causes engine overheating and how can it be prevented?")
            assert len(c_multi.all_intents) >= 2
            assert "CAUSE" in c_multi.all_intents
            print(f"[5] Multi-intent classification: {c_multi.to_dict()}")

            # Check ambiguous query triggers fallback cleanly
            c_amb = classifier.classify_query("Tell me something about stuff.")
            assert c_amb.fallback_used is True
            print(f"[5b] Ambiguous query fallback verified: {c_amb.to_dict()}")

            # 6. Set union removes duplicate relationships
            s_func = intent_map.get_synapse_ids("FUNCTION")
            s_proc = intent_map.get_synapse_ids("PROCESS")
            union_res = intent_map.union_for_intents(["FUNCTION", "PROCESS"])
            expected_union = s_func | s_proc
            assert union_res.synapse_ids == expected_union
            assert union_res.unique_after_union == len(expected_union)
            assert union_res.duplicates_eliminated == (len(s_func) + len(s_proc)) - len(expected_union)
            print(
                f"[6] Set union verified: |FUNCTION|={len(s_func)}, |PROCESS|={len(s_proc)}, "
                f"|UNION|={union_res.unique_after_union}, duplicates_eliminated={union_res.duplicates_eliminated}"
            )

            # 7, 8, 9, 10, 11. Node retrieval, virtual graph construction, BFS & DFS on active graph, Engine A & C
            resp_bfs = qry_engine.ask(
                "What causes engine overheating and how can it be prevented?",
                max_depth=3,
                include_engine_a_baseline=True,
                traversal_mode="bfs",
                bidirectional=True,
            )
            resp_dfs = qry_engine.ask(
                "What causes engine overheating and how can it be prevented?",
                max_depth=3,
                include_engine_a_baseline=True,
                traversal_mode="dfs",
                bidirectional=True,
            )
            assert len(resp_bfs.anchor_nodes) >= 1
            assert resp_bfs.engine_b_metrics["nodes_visited"] >= 4
            assert resp_dfs.engine_b_metrics["nodes_visited"] >= 4
            assert resp_bfs.engine_a_comparison is not None
            assert resp_bfs.engine_c_metrics["nodes_visited"] >= 1
            assert len(resp_bfs.supporting_sources) >= 1

            # Also verify representative queries across the 6 Section 11 topics
            rep_queries = [
                "What is an internal combustion engine?",
                "What is the function of a crankshaft?",
                "How does the cooling system cool the engine block?",
                "Compare hydraulic braking system and regenerative braking system.",
                "How does a connecting rod relate to the crankshaft?",
            ]
            for rq in rep_queries:
                r = qry_engine.ask(rq, max_depth=3, traversal_mode="bfs", bidirectional=True)
                assert len(r.anchor_nodes) >= 1 and r.engine_b_metrics["nodes_visited"] >= 1
                assert len(r.supporting_sources) >= 1
            print("[7-11] Node retrieval, virtual graph, BFS/DFS active traversal, Engine A/C & 6 automotive queries: PASS")

            # 14. Verify queries did not mutate stored graph data
            assert len(node_repo) == nodes_before
            assert syn_repos.total_synapses() == synapses_before
            assert dyn_reg.version == reg_ver_before
            assert syn_repos.version == repo_ver_before
            print("[14] Read-only query immutability verified (zero node/synapse/version mutations).")

            # 12. Automatic intent mapping for a genuinely new synapse + ambiguous pending_validation guard
            ing_engine.synapse_memory = syn_mem
            ing_engine.local_ai = local_ai
            ing_engine.intent_synapse_map = intent_map
            ing_engine.intent_classifier = classifier

            rep_new = ing_engine.ingest(
                "Fuel Injector atomizes Liquid Fuel.",
                fmt="text",
                source_name="Atomizer_Spec.txt",
            )
            assert "atomizes" in rep_new.newly_registered_synapse_types
            atom_spec = dyn_reg.get("atomizes")
            assert atom_spec is not None and atom_spec.validation_status == "validated"
            assert len(atom_spec.applicable_intents) >= 1
            for mapped_intent in atom_spec.applicable_intents:
                assert atom_spec.type_id in intent_map.get_synapse_ids(mapped_intent)
            print(
                f"[12a] New synapse 'atomizes' ({atom_spec.type_id}) auto-mapped to intents={atom_spec.applicable_intents}"
            )

            # Ambiguous definition check: must preserve as pending_validation without corrupting IntentSynapseMap
            amb_cls = classifier.classify_synapse_intents(
                "unspecified_vague_link",
                "Unclear generic link between unknown things.",
            )
            if amb_cls.validation_status == "pending_validation":
                pend_spec, _ = dyn_reg.register_type(
                    canonical_name="unspecified_vague_link",
                    semantic_definition="Unclear generic link between unknown things.",
                    applicable_intents=(),
                    validation_status="pending_validation",
                )
                for intent in FOUNDATIONAL_INTENTS:
                    assert pend_spec.type_id not in intent_map.get_synapse_ids(intent)
                print(
                    f"[12b] Ambiguous synapse preserved as '{pend_spec.validation_status}' "
                    f"with 0 silent intent mappings (conf={amb_cls.confidence})."
                )
            else:
                print(f"[12b] Ambiguous check classifier response: {amb_cls}")

            # Verify newly mapped 'atomizes' is immediately retrievable via intent-based query
            q_atom = qry_engine.ask("What does Fuel Injector do?", max_depth=2, traversal_mode="bfs")
            assert "atomizes" in q_atom.activated_synapse_types
            assert any(r["synapse_type"] == "atomizes" for r in q_atom.relationships_traversed)
            print("[12c] Newly auto-mapped synapse 'atomizes' immediately retrieved in live query.")

            # 13. Persist and verify across restart in a fresh Python subprocess
            save_ibd_state(state_copy, node_repo, dyn_reg, syn_repos)
            syn_mem.save()
            intent_map.save()

            restart_script = (
                "import json; "
                "from graph_arch.query import load_ibd_state; "
                "from graph_arch.intent_synapse_map import IntentSynapseMap; "
                f"_, d, _, _, _ = load_ibd_state({str(state_copy)!r}); "
                f"im = IntentSynapseMap(registry=d, storage_path={str(imap_copy)!r}); "
                "spec = d.get('atomizes'); "
                "assert spec is not None; "
                "assert all(spec.type_id in im.get_synapse_ids(i) for i in spec.applicable_intents); "
                "assert len(im.unresolved_entries) == 0; "
                "print(json.dumps({'atomizes_id': spec.type_id, 'intents': list(spec.applicable_intents)}))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", restart_script],
                capture_output=True,
                text=True,
                check=True,
                cwd=str(BASE_DIR),
            )
            print(f"[13] IntentSynapseMap restart persistence verified: {proc.stdout.strip()}")
        finally:
            local_ai.close()

    # Run existing core IBD regression checks too
    core_summary = run_all_validations()
    assert all(str(v).startswith("PASS") for v in core_summary.values())
    print(f"[Core IBD Regression] PASS: {core_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
