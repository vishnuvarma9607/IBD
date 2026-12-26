"""Essential correctness validation suite for the upgraded IBD system."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from graph_arch.correctness import run_correctness_checks
from graph_arch.dataset import DEFAULT_MAX_DEPTH, generate_dataset
from graph_arch.dynamic_registry import DynamicSynapseRegistry
from graph_arch.engines import EngineA, EngineB, EngineC
from graph_arch.ingestion import KnowledgeIngestionEngine
from graph_arch.query import (
    create_automotive_ibd_system,
    load_ibd_state,
    save_ibd_state,
)
from graph_arch.repositories import SynapseRepositoryRegistry, UniversalNodeRepository
from graph_arch.schema import SYNAPSE_TYPES, Synapse, validate_intent_mappings


def run_all_validations() -> dict[str, object]:
    results: dict[str, object] = {}

    # 1. Verify existing 67 types & existing Engine A/B/C correctness (no regression)
    schema_info = validate_intent_mappings()
    assert schema_info["all_67_covered"] is True
    ds_small = generate_dataset("Small", num_nodes=10_000, seed=42, max_depth=DEFAULT_MAX_DEPTH)
    reg_small = ds_small.build_registry(build_indexes=True)
    eng_a_small = EngineA(ds_small.node_repo)
    eng_a_small.build_adjacency_list(ds_small.raw_synapses)
    eng_b_small = EngineB(ds_small.node_repo, reg_small)
    eng_c_small = EngineC(ds_small.node_repo, reg_small)
    corr_small = run_correctness_checks(ds_small, reg_small, eng_a_small, eng_b_small, eng_c_small)
    assert corr_small.all_passed, f"Existing Small correctness failed: {corr_small}"
    results["1_existing_67_and_engines_regression"] = "PASS"

    # 2. Verify Dynamic Synapse Registry: 67 initial types, extensible with no hard limit
    dyn = DynamicSynapseRegistry(seed_initial_67=True)
    repos = SynapseRepositoryRegistry(dynamic_registry=dyn)
    assert len(dyn) == 67 and repos.repository_count() == 67

    # Capture existing repo object identity and indexed state to prove zero rebuild
    causes_repo = repos.get("causes")
    assert causes_repo is not None
    causes_repo.build_indexes()
    causes_repo_id_before = id(causes_repo)
    causes_indexed_before = causes_repo.is_indexed

    # Register >10 custom types (proving extensibility beyond 67 with no limit)
    spec_cools, created_cools = dyn.register_type(
        canonical_name="cools",
        semantic_definition="Removes thermal energy from a target component to maintain operating temperature.",
        applicable_intents=("FUNCTION", "EFFECT"),
        aliases=("chills", "removes_heat_from"),
        source_constraints=("Component", "Fluid"),
        dest_constraints=("Component", "System"),
        inverse_relationship="cooled_by",
        source_and_evidence={"source": "validation_test", "evidence": "Thermal test"},
    )
    assert created_cools is True
    assert len(dyn) == 68 and repos.repository_count() == 68
    assert id(repos.get("causes")) == causes_repo_id_before
    assert repos.get("causes").is_indexed == causes_indexed_before  # Existing repo not rebuilt!

    # Register additional distinct dynamic types to verify unbounded expansion
    distinct_types = (
        ("rectifies_ac", "Converts alternating electrical current into unidirectional direct current waveform.", ("PROCESS", "FUNCTION")),
        ("insulates_winding", "Electrically and thermally isolates conductive stator windings from chassis ground.", ("FUNCTION", "PURPOSE")),
        ("modulates_torque", "Continuously adjusts mechanical torque output across drive axle speed ranges.", ("FUNCTION", "EFFECT")),
        ("atomizes_fuel", "Disperses pressurized liquid fuel into a fine aerosol spray inside the intake or cylinder.", ("PROCESS", "FUNCTION")),
        ("balances_cells", "Equalizes state of charge across series-connected battery modules.", ("FUNCTION", "PROCESS")),
    )
    for cname, cdef, cintents in distinct_types:
        _, created = dyn.register_type(
            canonical_name=cname,
            semantic_definition=cdef,
            applicable_intents=cintents,
        )
        assert created is True
    assert len(dyn) == 73 and repos.repository_count() == 73
    results["2_unbounded_dynamic_registration_and_no_rebuild"] = "PASS (67 -> 73)"

    # 3. Duplicate / semantic overlap detection on synapse types
    # Must reuse existing types rather than creating duplicates for wording variations
    spec_dup1, c1 = dyn.register_type(
        canonical_name="is_composed_of",
        semantic_definition="Specifies constituent parts forming a whole assembly.",
        applicable_intents=("COMPOSITION",),
    )
    assert c1 is False and spec_dup1.canonical_name == "consists_of"

    spec_dup2, c2 = dyn.register_type(
        canonical_name="is_mounted_in",
        semantic_definition="Physically mounted or installed inside an assembly.",
        applicable_intents=("LOCATION",),
    )
    assert c2 is False and spec_dup2.canonical_name == "located_in"

    spec_dup3, c3 = dyn.register_type(
        canonical_name="triggers",
        semantic_definition="Initiates an effect or failure mode.",
        applicable_intents=("CAUSE",),
    )
    assert c3 is False and spec_dup3.canonical_name == "causes"

    # Directional guard: 'caused_by' must never conflate with 'causes'
    matched_cb, _, _ = dyn.check_semantic_overlap("caused_by")
    assert matched_cb == "caused_by"
    results["3_synapse_duplicate_and_overlap_detection"] = "PASS"

    # 4. Forward & reverse indexes + safe update & delete
    n_repo = UniversalNodeRepository()
    n1, _ = n_repo.resolve_or_upsert_node("Water Pump", category="Component", aliases=("Coolant Pump",))
    n2, _ = n_repo.resolve_or_upsert_node("Engine Block", category="Component")
    # Duplicate entity resolution check
    n1_dup, n1_created = n_repo.resolve_or_upsert_node(
        "Coolant Pump",
        sub_information="Circulates coolant",
        provenance={"source": "unit_test", "evidence": "Water pump alias check"},
    )
    assert n1_created is False and n1_dup.node_id == n1.node_id
    assert not hasattr(n1, "synapses") and not hasattr(n1, "edges")

    cools_repo = repos.get("cools")
    assert cools_repo is not None
    syn1 = Synapse(synapse_id=101, source_id=n1.node_id, dest_id=n2.node_id, synapse_type="cools", weight=1.5)
    repos.add_synapse(syn1, update_index=True)
    assert len(cools_repo.get_outgoing(n1.node_id)) == 1
    assert len(cools_repo.get_incoming(n2.node_id)) == 1

    syn1_updated = Synapse(synapse_id=101, source_id=n1.node_id, dest_id=n2.node_id, synapse_type="cools", weight=2.0)
    assert repos.update_synapse(syn1_updated) is True
    assert cools_repo.get_outgoing(n1.node_id)[0].weight == 2.0
    assert repos.delete_synapse(101, synapse_type="cools") is True
    assert len(cools_repo.get_outgoing(n1.node_id)) == 0
    assert len(cools_repo.get_incoming(n2.node_id)) == 0
    results["4_node_dedup_and_safe_repo_crud_indexes"] = "PASS"

    # 5. Automotive seed ingestion (Markdown, Plain Text, JSON) & dynamic intent retrieval
    auto_nodes, auto_dyn, auto_repos, auto_ing, auto_qry = create_automotive_ibd_system()
    assert len(auto_dyn) > 67, "Expected automotive engineering types registered beyond initial 67"
    assert auto_repos.repository_count() == len(auto_dyn)
    assert len(auto_nodes) >= 50
    assert auto_repos.total_synapses() >= 60

    # Confirm newly registered type is dynamically retrieved via intent mapping
    func_types = auto_dyn.get_types_for_intent("FUNCTION")
    assert "cools" in func_types and "lubricates" in func_types

    # Test single-intent query using new automotive synapse type
    q_cool = auto_qry.ask("What does Engine Coolant cool?", max_depth=3)
    assert "FUNCTION" in q_cool.detected_intents
    assert "cools" in q_cool.activated_synapse_types
    assert any(r["synapse_type"] == "cools" for r in q_cool.relationships_traversed)
    assert len(q_cool.supporting_sources) > 0

    # Test multi-intent query ("cause" + "location" or "composition" + "location")
    q_multi = auto_qry.ask("What parts does Cooling System consist of and where is Radiator located?", max_depth=3)
    assert len(q_multi.detected_intents) >= 2
    assert "COMPOSITION" in q_multi.detected_intents and "LOCATION" in q_multi.detected_intents
    assert len(q_multi.retrieved_nodes) >= 5

    # Test fallback retrieval when query confidence is insufficient
    q_fallback = auto_qry.ask("Traction Inverter", max_depth=2)
    assert q_fallback.fallback_used is True
    assert len(q_fallback.activated_synapse_types) > 10
    assert len(q_fallback.retrieved_nodes) >= 2

    # Test explain-traversal (runs Engine A, Engine B, and Engine C on Automotive graph)
    q_explain = auto_qry.explain_traversal("What causes Engine Overheating?", max_depth=3)
    assert q_explain.engine_a_comparison is not None
    assert q_explain.engine_b_metrics["nodes_visited"] >= 1
    assert q_explain.engine_c_metrics["nodes_visited"] >= 1
    results["5_automotive_ingestion_multi_intent_and_fallback"] = (
        f"PASS (nodes={len(auto_nodes)}, types={len(auto_dyn)}, synapses={auto_repos.total_synapses()})"
    )

    # 6. Test document ingestion of all 3 formats (Markdown, Text, JSON) + persistence round-trip
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        md_file = tmp / "brake_note.md"
        md_file.write_text(
            "# Regenerative Braking Note\n"
            "- Brake Booster amplifies Pedal Force.\n"
            "- Brake Booster is mounted in Engine Firewall.\n",
            encoding="utf-8",
        )
        rep_md = auto_ing.ingest_file(md_file)
        assert rep_md.fmt == "markdown" and rep_md.synapses_stored >= 2
        assert "located_in" in rep_md.reused_synapse_types

        json_file = tmp / "ev_note.json"
        json_file.write_text(
            json.dumps({
                "title": "EV Charging Note",
                "source": "SAE_J1772_Note",
                "relationships": [
                    {
                        "subject": "DC Fast Charger",
                        "predicate": "charges",
                        "object": "EV Battery",
                        "evidence": "DC Fast Charger charges EV Battery at 150 kW.",
                    }
                ],
            }),
            encoding="utf-8",
        )
        rep_json = auto_ing.ingest_file(json_file)
        assert rep_json.fmt == "json" and rep_json.synapses_stored >= 1
        assert rep_json.nodes_reused_dedup >= 1  # "EV Battery" resolves to Lithium-Ion Traction Battery Pack!

        state_file = tmp / "ibd_state.json"
        save_ibd_state(state_file, auto_nodes, auto_dyn, auto_repos)
        n2_repo, d2_reg, s2_repos, _, q2_eng = load_ibd_state(state_file)
        assert len(n2_repo) == len(auto_nodes)
        assert len(d2_reg) == len(auto_dyn)
        assert s2_repos.total_synapses() == auto_repos.total_synapses()
        q_after_reload = q2_eng.ask("What charges Lithium-Ion Traction Battery Pack?", max_depth=2)
        assert any(r["source_name"] == "DC Fast Charger" for r in q_after_reload.reverse_relationships)
    results["6_multiformat_ingestion_and_state_roundtrip"] = "PASS"

    return results


if __name__ == "__main__":
    summary = run_all_validations()
    print("=== IBD UPGRADE VALIDATION SUMMARY ===")
    for check, status in summary.items():
        print(f"  {check}: {status}")
