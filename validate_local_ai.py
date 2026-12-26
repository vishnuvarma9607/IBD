"""Essential validation suite for Local AI Model + Persistent SynapseMemory in IBD."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from graph_arch.dynamic_registry import DynamicSynapseRegistry
from graph_arch.ingestion import KnowledgeIngestionEngine
from graph_arch.local_ai import (
    DEFAULT_MODEL_ID,
    SYNAPSE_MEMORY_SYSTEM_INSTRUCTION,
    LocalSynapseAI,
    resolve_local_model_path,
)
from graph_arch.query import create_automotive_ibd_system, load_ibd_state, save_ibd_state
from graph_arch.repositories import SynapseRepositoryRegistry, UniversalNodeRepository
from graph_arch.synapse_memory import SynapseMemory
from validate_ibd import run_all_validations


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        mem_path = tmp / "synapse_memory.json"
        state_path = tmp / "ibd_state.json"

        # Check 1: Local AI model is identified / installed locally
        snap = resolve_local_model_path(DEFAULT_MODEL_ID)
        assert snap is not None and snap.exists(), f"Local model {DEFAULT_MODEL_ID} not found in cache"
        print(f"[1] Local model installed: {DEFAULT_MODEL_ID} at {snap}")

        # Initialize IBD with 67 initial types first to verify exact 67-name sync
        reg_67 = DynamicSynapseRegistry(seed_initial_67=True)
        mem_67 = SynapseMemory(registry=reg_67, storage_path=tmp / "mem67.json")
        assert len(mem_67) == 67
        assert set(mem_67.get_all()) == set(reg_67.all_canonical_names())
        raw_mem_json = json.loads((tmp / "mem67.json").read_text(encoding="utf-8"))
        assert list(raw_mem_json.keys()) == ["synapse_names"], "SynapseMemory must store ONLY synapse names"

        # Initialize full Automotive IBD system + SynapseMemory + LocalSynapseAI
        node_repo, dyn_reg, syn_repos, ing_engine, qry_engine = create_automotive_ibd_system()
        syn_mem = SynapseMemory(registry=dyn_reg, storage_path=mem_path)
        assert len(syn_mem) == len(dyn_reg)
        assert set(syn_mem.get_all()) == set(dyn_reg.all_canonical_names())
        print(f"[3] SynapseMemory loaded from registry: 67 initial verified, automotive synced={len(syn_mem)} names")

        # Verify SynapseMemory refuses unregistered names
        try:
            syn_mem.add_registered("unregistered_ghost_type", dyn_reg)
            raise AssertionError("SynapseMemory accepted an unregistered synapse name")
        except ValueError:
            pass

        # Connect Local MLX AI to SynapseMemory
        ai = LocalSynapseAI(synapse_memory=syn_mem, model_id=DEFAULT_MODEL_ID)
        try:
            # Check 2: Local inference works
            ping_out = ai.generate(
                "Reply with one word: READY",
                "Confirm local Apple Silicon MLX inference.",
                max_tokens=16,
            )
            assert len(ping_out) > 0
            print(f"[2] Local MLX inference works on {ai.device}: output={ping_out!r}")

            # Check 5: Explicit system instruction verified
            expected_instr = (
                "IBD has a persistent Synapse Memory Layer containing the names of all currently "
                "registered synapse types. You must consult this memory before selecting or proposing "
                "a new synapse type. Do not assume that the available relationship vocabulary is "
                "limited to the names supplied in the current prompt."
            )
            assert ai.system_instruction == expected_instr
            print("[5] Explicit SynapseMemory system instruction verified.")

            # Check 4: AI can search and retrieve existing names via memory interface
            search_res = ai.consult_memory("search_memory", "located")
            assert "located_in" in search_res["results"]
            rel_res = ai.consult_memory("retrieve_relevant", "cool")
            assert "cools" in rel_res["results"]
            exists_res = ai.consult_memory("check_exists", "consists_of")
            assert exists_res["exists"] is True
            all_res = ai.consult_memory("get_all_synapses")
            assert len(all_res["results"]) == len(syn_mem)
            print(
                f"[4] AI memory interface verified: search('located')={search_res['results']}, "
                f"retrieve('cool')={rel_res['results']}, exists('consists_of')={exists_res['exists']}"
            )

            # Attach LocalSynapseAI + SynapseMemory to KnowledgeIngestionEngine
            ing_engine.synapse_memory = syn_mem
            ing_engine.local_ai = ai

            # Check 6: Existing synapse types are reused rather than recreated
            types_before_reuse = len(dyn_reg)
            reuse_doc = (
                "Auxiliary Coolant Pump is mounted inside Engine Bay.\n"
                "Thermal Overload is triggered by Blocked Radiator.\n"
                "Cooling Module is composed of Radiator Core.\n"
            )
            rep_reuse = ing_engine.ingest(reuse_doc, fmt="text", source_name="AI_Reuse_Test.txt")
            assert len(dyn_reg) == types_before_reuse, (
                f"Expected reuse without adding new types, got {types_before_reuse} -> {len(dyn_reg)}: "
                f"{rep_reuse.newly_registered_synapse_types}"
            )
            assert "located_in" in rep_reuse.reused_synapse_types
            assert "caused_by" in rep_reuse.reused_synapse_types
            assert bool({"consists_of", "has_part", "contains"} & set(rep_reuse.reused_synapse_types))
            print(
                f"[6] Reuse verified (0 new types added): reused={rep_reuse.reused_synapse_types}"
            )

            # Check 7 & 8: Genuinely new synapse is registered & automatically added to SynapseMemory
            types_before_new = len(dyn_reg)
            new_doc = "Fuel Injector atomizes Liquid Fuel.\n"
            rep_new = ing_engine.ingest(new_doc, fmt="text", source_name="AI_NewType_Test.txt")
            assert len(dyn_reg) == types_before_new + 1, f"Expected 1 new type, got {rep_new}"
            new_type_name = rep_new.newly_registered_synapse_types[0]
            assert syn_mem.exists(new_type_name), f"'{new_type_name}' missing from SynapseMemory"
            assert syn_repos.get(new_type_name) is not None
            assert len(syn_repos.get(new_type_name)) == 1
            print(
                f"[7 & 8] New type registered & persisted to SynapseMemory: '{new_type_name}' "
                f"(registry={len(dyn_reg)}, memory={len(syn_mem)})"
            )

            # Check 9: New name can be retrieved by AI immediately
            imm_search = ai.consult_memory("search_memory", new_type_name[:5])
            imm_exists = ai.consult_memory("check_exists", new_type_name)
            assert new_type_name in imm_search["results"] and imm_exists["exists"] is True
            print(f"[9] Immediate AI retrieval verified: search={imm_search['results']}")

            # Measure actual input-token difference across all AI consultations
            consultations = rep_reuse.ai_consultations + rep_new.ai_consultations
            token_rows = []
            for c in consultations:
                dec_tok = c["step2_input_tokens"]
                full_tok = c["full_vocabulary_input_tokens"]
                two_step_tok = c["memory_guided_input_tokens"]
                dec_saving_pct = round(((full_tok - dec_tok) / full_tok) * 100.0, 2)
                two_step_saving_pct = round(((full_tok - two_step_tok) / full_tok) * 100.0, 2)
                token_rows.append({
                    "predicate": c["predicate_phrase"],
                    "action": c["action"],
                    "resolved": c["synapse_name"],
                    "matches": c["memory_matches"],
                    "step1_tokens": c["step1_input_tokens"],
                    "step2_decision_tokens": dec_tok,
                    "two_step_total_tokens": two_step_tok,
                    "full_vocab_tokens": full_tok,
                    "decision_step_reduction_pct": dec_saving_pct,
                    "two_step_reduction_pct": two_step_saving_pct,
                    "inference_ms": c["inference_ms"],
                })
        finally:
            ai.close()

        # Check 10: SynapseMemory retains contents after application restart (fresh subprocess)
        save_ibd_state(state_path, node_repo, dyn_reg, syn_repos)
        restart_code = (
            "import json; "
            "from graph_arch.query import load_ibd_state; "
            "from graph_arch.synapse_memory import SynapseMemory; "
            f"_, d, _, _, _ = load_ibd_state({str(state_path)!r}); "
            f"m = SynapseMemory(storage_path={str(mem_path)!r}); "
            f"assert m.exists({new_type_name!r}); "
            "assert len(m) == len(d); "
            "assert set(m.get_all()) == set(d.all_canonical_names()); "
            "print(json.dumps({'restarted_memory_count': len(m), 'has_new_type': m.exists(" + repr(new_type_name) + ")}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", restart_code],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(Path(__file__).resolve().parent),
        )
        restart_info = json.loads(proc.stdout.strip())
        print(f"[10] Restart persistence verified in fresh process: {restart_info}")

    # Check 11: Existing IBD architecture continues to work
    existing_summary = run_all_validations()
    assert all(str(v).startswith("PASS") for v in existing_summary.values())
    print(f"[11] Existing IBD architecture validation: {existing_summary}")

    print("\n=== ACTUAL INPUT-TOKEN COMPARISON (Qwen2.5-3B-Instruct-4bit Tokenizer) ===")
    for r in token_rows:
        print(
            f"  [{r['predicate']}] -> {r['action']}('{r['resolved']}') | "
            f"matches={len(r['matches'])} | "
            f"decision_step={r['step2_decision_tokens']} tok vs full_vocab={r['full_vocab_tokens']} tok "
            f"(-{r['decision_step_reduction_pct']}%) | "
            f"2-step_total={r['two_step_total_tokens']} tok (-{r['two_step_reduction_pct']}%) | "
            f"{r['inference_ms']} ms"
        )

    avg_dec = sum(r["step2_decision_tokens"] for r in token_rows) / len(token_rows)
    avg_two = sum(r["two_step_total_tokens"] for r in token_rows) / len(token_rows)
    avg_full = sum(r["full_vocab_tokens"] for r in token_rows) / len(token_rows)
    print(
        f"  AVERAGE: decision_step={avg_dec:.1f} tok vs full_vocab={avg_full:.1f} tok "
        f"(-{((avg_full - avg_dec) / avg_full) * 100.0:.2f}%) | "
        f"2-step_total={avg_two:.1f} tok (-{((avg_full - avg_two) / avg_full) * 100.0:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
