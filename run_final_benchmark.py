"""Final Comprehensive Benchmark & Comparative Evaluation Runner for IBD.

Executes Experiments A, B, C, D, and E using the existing IBD snapshot
and local Qwen2.5-3B-Instruct-4bit (MLX) without mutating stored knowledge.

Outputs:
- GRAPH_TRAVERSAL_RESULTS.csv
- LLM_COMPARISON_RESULTS.csv
- INGESTION_QUALITY_RESULTS.json
- TOKEN_COMPARISON_RESULTS.csv
- FINAL_BENCHMARK_RESULTS.csv
- FINAL_BENCHMARK_RESULTS.json
"""

from __future__ import annotations

from collections import Counter, deque
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import statistics
import time
import tracemalloc
from typing import Any

import mlx.core as mx
import mlx_lm

from graph_arch.automotive_seed import (
    AUTOMOTIVE_JSON_DOC,
    AUTOMOTIVE_MARKDOWN_DOC,
    AUTOMOTIVE_TEXT_DOC,
)
from graph_arch.dynamic_registry import DynamicSynapseRegistry
from graph_arch.engines import EngineA, EngineB, EngineC, VirtualGraphView
from graph_arch.ingestion import KnowledgeIngestionEngine
from graph_arch.intent_classifier import IntentClassifier
from graph_arch.intent_synapse_map import IntentSynapseMap
from graph_arch.local_ai import DEFAULT_MODEL_ID, LocalSynapseAI, resolve_local_model_path
from graph_arch.query import IBDQueryEngine, load_ibd_state
from graph_arch.repositories import SynapseRepositoryRegistry, UniversalNodeRepository
from graph_arch.schema import FOUNDATIONAL_INTENTS, Synapse
from graph_arch.synapse_memory import SynapseMemory

BASE_DIR = Path(__file__).resolve().parent
STATE_PATH = BASE_DIR / ".ibd_state.json"
MEM_PATH = BASE_DIR / ".ibd_synapse_memory.json"
IMAP_PATH = BASE_DIR / ".ibd_intent_synapse_map.json"
QUESTIONS_PATH = BASE_DIR / "EVALUATION_QUESTIONS.json"
GT_PATH = BASE_DIR / "GROUND_TRUTH_ANSWERS.json"

GRAPH_TRAV_REPS = 5
GRAPH_WARMUP_REPS = 2
MAX_TRAV_DEPTH = 3
LLM_CONTEXT_DEPTH = 2
FOUR_STROKE_DOC = (
    "A four-stroke spark-ignition engine operates through four stages: intake, compression, power and exhaust. "
    "During the intake stroke, the piston moves downward while the intake valve is open, allowing the air-fuel mixture to enter the cylinder. "
    "During compression, both valves are closed and the piston moves upward, compressing the mixture. "
    "Near the end of compression, the spark plug ignites the mixture. "
    "The expanding gases push the piston downward during the power stroke. "
    "The connecting rod transfers the force from the piston to the crankshaft, which converts reciprocating motion into rotational motion. "
    "During the exhaust stroke, the exhaust valve opens and the piston moves upward, forcing exhaust gases out of the cylinder. "
    "The camshaft controls the opening and closing of the engine valves."
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], p: float) -> float:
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


def measure_peak_kb(fn) -> float:
    gc.collect()
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak / 1024.0, 3)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# A3: Conventional Adjacency-List Control (exact same active vertices & edges)
# ---------------------------------------------------------------------------
class AdjacencyControl:
    """Standard adjacency-list control containing ONLY A2's active graph edges."""

    def __init__(self, active_synapses: list[Synapse]) -> None:
        t0 = time.perf_counter_ns()
        fwd: dict[int, list[Synapse]] = {}
        rev: dict[int, list[Synapse]] = {}
        for syn in active_synapses:
            fwd.setdefault(syn.source_id, []).append(syn)
            rev.setdefault(syn.dest_id, []).append(syn)
        self.fwd = fwd
        self.rev = rev
        self.build_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    def traverse(self, start_node: int, max_depth: int, mode: str = "bfs") -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        visited: set[int] = {start_node}
        edges_examined = 0
        if mode == "bfs":
            q: deque[tuple[int, int]] = deque([(start_node, 0)])
            while q:
                u, d = q.popleft()
                if d >= max_depth:
                    continue
                nd = d + 1
                for syn in self.fwd.get(u, ()):
                    edges_examined += 1
                    if syn.dest_id not in visited:
                        visited.add(syn.dest_id)
                        q.append((syn.dest_id, nd))
                for syn in self.rev.get(u, ()):
                    edges_examined += 1
                    if syn.source_id not in visited:
                        visited.add(syn.source_id)
                        q.append((syn.source_id, nd))
        elif mode == "dfs":
            st: list[tuple[int, int]] = [(start_node, 0)]
            while st:
                u, d = st.pop()
                if d >= max_depth:
                    continue
                nd = d + 1
                for syn in reversed(self.rev.get(u, ())):
                    edges_examined += 1
                    if syn.source_id not in visited:
                        visited.add(syn.source_id)
                        st.append((syn.source_id, nd))
                for syn in reversed(self.fwd.get(u, ())):
                    edges_examined += 1
                    if syn.dest_id not in visited:
                        visited.add(syn.dest_id)
                        st.append((syn.dest_id, nd))
        else:
            raise ValueError(mode)
        trav_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return {
            "visited_nodes": visited,
            "nodes_visited": len(visited),
            "edges_examined": edges_examined,
            "traversal_ms": trav_ms,
        }


# ---------------------------------------------------------------------------
# Conventional BM25 RAG over the exact 4 Automotive source documents
# ---------------------------------------------------------------------------
def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Pure-Python BM25 document chunk retriever over the 4 source documents."""

    def __init__(self) -> None:
        t0 = time.perf_counter_ns()
        self.chunks: list[dict[str, str]] = []
        self._build_chunks()
        self.doc_tokens = [_tokenize_bm25(c["text"]) for c in self.chunks]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.tf: list[Counter[str]] = [Counter(t) for t in self.doc_tokens]
        df: Counter[str] = Counter()
        for tset in (set(t) for t in self.doc_tokens):
            for tok in tset:
                df[tok] += 1
        n_docs = len(self.chunks)
        self.idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }
        self.index_build_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 4)

    def _build_chunks(self) -> None:
        # 1. Markdown doc
        for line in AUTOMOTIVE_MARKDOWN_DOC.splitlines():
            s = line.strip().lstrip("-* ").strip()
            if s and not s.startswith("#"):
                self.chunks.append({"source": "SAE_Automotive_Systems_Manual.md", "text": s})
        # 2. Plain text doc
        for line in AUTOMOTIVE_TEXT_DOC.splitlines():
            s = line.strip()
            if s and "." in s:
                self.chunks.append({"source": "Bosch_Chassis_and_Electrical_Guide.txt", "text": s})
        # 3. JSON doc
        for ent in AUTOMOTIVE_JSON_DOC.get("entities", []):
            desc = f"{ent['name']} ({', '.join(ent.get('aliases', []))}): {ent['description']}."
            self.chunks.append({"source": "ISO_26262_EV_Powertrain_Handbook.json", "text": desc})
        for fact in AUTOMOTIVE_JSON_DOC.get("facts", []):
            self.chunks.append({"source": "ISO_26262_EV_Powertrain_Handbook.json", "text": fact})
        # 4. Four-stroke doc
        for sent in re.split(r"(?<=[.!?])\s+", FOUR_STROKE_DOC.strip()):
            if sent:
                self.chunks.append({"source": "Four_Stroke_Spark_Ignition_Engine", "text": sent})

    def retrieve(self, query: str, top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter_ns()
        q_toks = _tokenize_bm25(query)
        scored: list[tuple[float, int]] = []
        for idx, tf_doc in enumerate(self.tf):
            dl = self.doc_lens[idx]
            score = 0.0
            for qt in q_toks:
                if qt not in tf_doc:
                    continue
                f = tf_doc[qt]
                idf = self.idf.get(qt, 0.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avgdl))
            if score > 0.0:
                scored.append((score, idx))
        scored.sort(key=lambda kv: (-kv[0], kv[1]))
        hits = [
            {
                "score": round(sc, 4),
                "source": self.chunks[i]["source"],
                "text": self.chunks[i]["text"],
            }
            for sc, i in scored[:top_k]
        ]
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return hits, elapsed_ms


# ---------------------------------------------------------------------------
# Deterministic Structured Answer Scoring Rubric (Section 6)
# ---------------------------------------------------------------------------
def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\-%]+", " ", t.lower())).strip()


def _element_present(elem: str, text_norm: str) -> bool:
    e_norm = _norm_text(elem)
    if e_norm in text_norm:
        return True
    toks = [t for t in e_norm.split() if len(t) > 1]
    if not toks:
        return False
    return all(t in text_norm for t in toks)


def score_answer(
    answer: str,
    retrieved_texts: list[str],
    retrieved_sources: list[str],
    gt: dict[str, Any],
    is_standalone_llm: bool = False,
) -> dict[str, float]:
    ans_norm = _norm_text(answer)
    ctx_norm = _norm_text(" ".join(retrieved_texts))
    elements = gt["expected_answer_elements"]

    # Completeness: fraction of expected answer elements present in generated answer
    ans_hits = sum(1 for el in elements if _element_present(el, ans_norm))
    completeness = ans_hits / max(1, len(elements))

    # Retrieval Recall: fraction of expected elements present in retrieved context
    if is_standalone_llm:
        retrieval_recall = 0.0
        retrieval_precision = 0.0
        groundedness = 0.0
        citation_accuracy = 0.0
    else:
        ret_hits = sum(1 for el in elements if _element_present(el, ctx_norm))
        retrieval_recall = ret_hits / max(1, len(elements))

        # Retrieval Precision: fraction of retrieved items matching anchor entity or expected elements
        expected_terms = [gt["question_id"], *(gt.get("expected_nodes", [])), *elements]
        relevant_items = 0
        for rtxt in retrieved_texts:
            rn = _norm_text(rtxt)
            if any(_element_present(term, rn) for term in expected_terms if len(term) > 2):
                relevant_items += 1
        retrieval_precision = relevant_items / max(1, len(retrieved_texts))

        # Groundedness: fraction of numeric values & expected claims in answer supported by context
        ans_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", ans_norm))
        ctx_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", ctx_norm))
        num_ok = (len(ans_nums & ctx_nums) / len(ans_nums)) if ans_nums else 1.0

        ans_sents = [s.strip() for s in re.split(r"[.!?]+", answer) if len(s.strip()) > 6]
        if ans_sents:
            ctx_words = set(w for w in ctx_norm.split() if len(w) > 3)
            supported_sents = 0
            for sent in ans_sents:
                sw = set(w for w in _norm_text(sent).split() if len(w) > 3)
                if not sw or (len(sw & ctx_words) / len(sw)) >= 0.35:
                    supported_sents += 1
            sent_support = supported_sents / len(ans_sents)
        else:
            sent_support = 0.0
        groundedness = round(0.5 * num_ok + 0.5 * sent_support, 4)

        # Citation Accuracy: whether supporting ground-truth sources are present in retrieved/cited sources
        gt_sources = set(gt["supporting_sources"])
        ret_src_set = set(retrieved_sources)
        cited_in_ans = any(s.lower() in answer.lower() for s in gt_sources)
        citation_accuracy = 1.0 if ((gt_sources & ret_src_set) and (cited_in_ans or bool(gt_sources & ret_src_set))) else 0.0

    # Accuracy rubric: checks numeric/factual fidelity + completeness without contradiction
    has_refusal = any(p in ans_norm for p in ("not available", "not provided", "do not know", "cannot determine", "no information"))
    # Numeric check for QUANTITY queries (wrong numbers = 0.0 accuracy!)
    gt_nums = {el for el in elements if re.match(r"^\d+(?:\.\d+)?$", el)}
    if gt_nums:
        nums_matched = sum(1 for n in gt_nums if n in ans_norm)
        if nums_matched == len(gt_nums) and completeness >= 0.66:
            accuracy = 1.0
        elif nums_matched >= 1 and not has_refusal:
            accuracy = 0.5
        else:
            accuracy = 0.0
    else:
        if has_refusal and completeness < 0.34:
            accuracy = 0.0
        elif completeness >= 0.75:
            accuracy = 1.0
        elif completeness >= 0.40:
            accuracy = 0.5
        else:
            accuracy = 0.0

    return {
        "accuracy": round(accuracy, 4),
        "completeness": round(completeness, 4),
        "groundedness": round(groundedness, 4),
        "retrieval_precision": round(retrieval_precision, 4),
        "retrieval_recall": round(retrieval_recall, 4),
        "citation_accuracy": round(citation_accuracy, 4),
    }


# ---------------------------------------------------------------------------
# Experiment C: Knowledge Ingestion Quality Evaluation (Isolated Temp State)
# ---------------------------------------------------------------------------
def evaluate_ingestion_quality(local_ai: LocalSynapseAI) -> dict[str, Any]:
    # Gold-standard automotive evaluation sentences (held out from static seed testing)
    gold_cases: list[dict[str, Any]] = [
        {
            "text": "Supercharger compresses Intake Air.",
            "entities": {"Supercharger", "Intake Air"},
            "triple": ("Supercharger", "compresses", "Intake Air"),
            "source": "Eval_Powertrain_Manual.txt",
        },
        {
            "text": "Oil Cooler cools Engine Oil.",
            "entities": {"Oil Cooler", "Engine Oil"},
            "triple": ("Oil Cooler", "cools", "Engine Oil"),
            "source": "Eval_Cooling_Manual.txt",
        },
        {
            "text": "Wheel Hub Sensor monitors Wheel Speed.",
            "entities": {"Wheel Hub Sensor", "Wheel Speed"},
            "triple": ("Wheel Hub Sensor", "monitors", "Wheel Speed"),
            "source": "Eval_Chassis_Manual.txt",
        },
        {
            "text": "Boost Controller regulates Turbocharger Boost Pressure.",
            "entities": {"Boost Controller", "Turbocharger Boost Pressure"},
            "triple": ("Boost Controller", "regulates", "Turbocharger Boost Pressure"),
            "source": "Eval_Powertrain_Manual.txt",
        },
        {
            "text": "Catalytic Converter is mounted in Exhaust Manifold.",
            "entities": {"Catalytic Converter", "Exhaust Manifold"},
            "triple": ("Catalytic Converter", "located_in", "Exhaust Manifold"),
            "source": "Eval_Exhaust_Manual.txt",
        },
        {
            "text": "Air Filter filters Intake Air.",
            "entities": {"Air Filter", "Intake Air"},
            "triple": ("Air Filter", "filters", "Intake Air"),
            "source": "Eval_Powertrain_Manual.txt",
        },
        {
            "text": "High-Voltage Cable transfers Electrical Power to Traction Inverter.",
            "entities": {"High-Voltage Cable", "Traction Inverter"},
            "triple": ("High-Voltage Cable", "transfers_to", "Traction Inverter"),
            "source": "Eval_EV_Manual.txt",
        },
        {
            "text": "Brake Booster operates at 0.8 bar.",
            "entities": {"Brake Booster", "0.8 bar", "bar"},
            "triple": ("Brake Booster", "has_value", "0.8 bar"),
            "source": "Eval_Braking_Manual.txt",
        },
        {
            "text": "Clutch Fade is caused by Worn Friction Disc.",
            "entities": {"Clutch Fade", "Worn Friction Disc"},
            "triple": ("Clutch Fade", "caused_by", "Worn Friction Disc"),
            "source": "Eval_Powertrain_Manual.txt",
        },
        {
            "text": "Drive Shaft connects to Rear Differential.",
            "entities": {"Drive Shaft", "Rear Differential"},
            "triple": ("Drive Shaft", "connected_to", "Rear Differential"),
            "source": "Eval_Powertrain_Manual.txt",
        },
    ]

    # Duplicate/synonym stress tests + genuinely new relationship types
    synonym_reuse_cases = [
        ("EV Battery is mounted inside Underbody Chassis Floor.", "located_in"),
        ("Clutch Slip is triggered by Oil Contamination.", "caused_by"),
        ("Differential Assembly is composed of Ring Gear.", "consists_of"),
    ]
    new_type_cases = [
        ("Fuel Injector atomizes Liquid Fuel.", "atomizes"),
        ("Rectifier Bridge rectifies Alternating Current.", "rectifies"),
    ]

    # Run inside an isolated fresh copy of the IBD state
    n_repo, d_reg, s_repos, _, _ = load_ibd_state(STATE_PATH)
    mem_tmp = SynapseMemory(registry=d_reg, storage_path=BASE_DIR / ".tmp_eval_mem.json")
    imap_tmp = IntentSynapseMap(registry=d_reg, storage_path=BASE_DIR / ".tmp_eval_imap.json")
    classifier = IntentClassifier(local_ai=local_ai)
    # Swap local_ai's memory temporarily to isolated mem_tmp
    orig_mem = local_ai.synapse_memory
    local_ai.synapse_memory = mem_tmp
    ing = KnowledgeIngestionEngine(
        n_repo,
        d_reg,
        s_repos,
        synapse_memory=mem_tmp,
        local_ai=local_ai,
        intent_synapse_map=imap_tmp,
        intent_classifier=classifier,
    )

    try:
        ent_tp = ent_fp = ent_fn = 0
        rel_tp = rel_fp = rel_fn = 0
        cls_correct = 0
        dir_correct = 0
        prov_correct = 0

        for case in gold_cases:
            # Extract via pipeline & ingest
            chunks = ing._semantic_chunking(case["text"], "text", case["source"])
            extracted_ents, triples = ing._extract_from_chunks(case["text"], chunks, "text", "Automotive")
            pred_ents = {e.lower() for e in extracted_ents.keys()}
            gold_ents = {e.lower() for e in case["entities"]}
            tp_e = len(pred_ents & gold_ents)
            ent_tp += tp_e
            ent_fp += len(pred_ents - gold_ents)
            ent_fn += len(gold_ents - pred_ents)

            rep = ing.ingest(case["text"], fmt="text", source_name=case["source"], default_category="Automotive")
            exp_s, exp_p, exp_o = case["triple"]

            # Inspect stored synapses with matching source
            matched_syn = None
            for stype in s_repos.registered_types():
                repo = s_repos.get(stype)
                if repo is None:
                    continue
                for syn in repo.all_synapses():
                    meta = syn.metadata or {}
                    if meta.get("source") == case["source"]:
                        sn = n_repo.get_node(syn.source_id).canonical_name.lower()
                        dn = n_repo.get_node(syn.dest_id).canonical_name.lower()
                        if sn == exp_s.lower() and dn == exp_o.lower() and syn.synapse_type == exp_p:
                            matched_syn = syn
                            break
                        if sn == exp_s.lower() and dn == exp_o.lower():
                            matched_syn = syn
            if matched_syn is not None:
                rel_tp += 1
                dir_correct += 1
                if matched_syn.synapse_type == exp_p:
                    cls_correct += 1
                if (matched_syn.metadata or {}).get("source") == case["source"] and (matched_syn.metadata or {}).get("evidence"):
                    prov_correct += 1
            else:
                rel_fn += 1
            # Extra triples beyond expected count
            if rep.synapses_stored > (2 if exp_p == "has_value" else 1):
                rel_fp += rep.synapses_stored - (2 if exp_p == "has_value" else 1)

        # Duplicate node detection tests (EV Battery -> Lithium-Ion Traction Battery Pack, BMS -> Battery Management System)
        dup_node_tests = ["EV Battery", "BMS", "PMSM"]
        dup_node_hits = 0
        for alias_name in dup_node_tests:
            _, created = n_repo.resolve_or_upsert_node(alias_name, category="Component")
            if not created:
                dup_node_hits += 1

        # Duplicate synapse detection (synonym reuse without new type creation)
        types_before_syn_dup = len(d_reg)
        syn_dup_reused = 0
        for sent, exp_type in synonym_reuse_cases:
            r_syn = ing.ingest(sent, fmt="text", source_name="Dup_Syn_Eval.txt")
            if exp_type in r_syn.reused_synapse_types:
                syn_dup_reused += 1
        no_spurious_types = len(d_reg) == types_before_syn_dup

        # New synapse discovery, SynapseMemory retrieval, and IntentSynapseMap association
        new_reg_hits = 0
        new_mem_retrieval_hits = 0
        new_intent_map_hits = 0
        new_type_details: list[dict[str, Any]] = []
        for sent, exp_new in new_type_cases:
            r_new = ing.ingest(sent, fmt="text", source_name="New_Type_Eval.txt")
            created_hit = exp_new in r_new.newly_registered_synapse_types
            mem_hit = mem_tmp.exists(exp_new) and (exp_new in mem_tmp.search(exp_new[:4]))
            spec = d_reg.get(exp_new)
            intent_hit = (
                spec is not None
                and spec.validation_status == "validated"
                and len(spec.applicable_intents) >= 1
                and all(spec.type_id in imap_tmp.get_synapse_ids(i) for i in spec.applicable_intents)
            )
            if created_hit:
                new_reg_hits += 1
            if mem_hit:
                new_mem_retrieval_hits += 1
            if intent_hit:
                new_intent_map_hits += 1
            new_type_details.append({
                "sentence": sent,
                "expected_new_type": exp_new,
                "registered": r_new.newly_registered_synapse_types,
                "in_synapse_memory": mem_hit,
                "mapped_intents": list(spec.applicable_intents) if spec else [],
                "intent_map_synced": intent_hit,
            })

    finally:
        local_ai.synapse_memory = orig_mem
        for p in (BASE_DIR / ".tmp_eval_mem.json", BASE_DIR / ".tmp_eval_imap.json"):
            if p.exists():
                p.unlink()

    n_cases = len(gold_cases)
    ent_prec = ent_tp / max(1, ent_tp + ent_fp)
    ent_rec = ent_tp / max(1, ent_tp + ent_fn)
    rel_prec = rel_tp / max(1, rel_tp + rel_fp)
    rel_rec = rel_tp / max(1, rel_tp + rel_fn)

    return {
        "gold_cases_count": n_cases,
        "entity_extraction_precision": round(ent_prec, 4),
        "entity_extraction_recall": round(ent_rec, 4),
        "relationship_extraction_precision": round(rel_prec, 4),
        "relationship_extraction_recall": round(rel_rec, 4),
        "synapse_classification_accuracy": round(cls_correct / n_cases, 4),
        "relationship_direction_accuracy": round(dir_correct / n_cases, 4),
        "provenance_accuracy": round(prov_correct / n_cases, 4),
        "duplicate_node_detection_accuracy": round(dup_node_hits / len(dup_node_tests), 4),
        "duplicate_synapse_reuse_accuracy": round(syn_dup_reused / len(synonym_reuse_cases), 4),
        "no_spurious_types_created": no_spurious_types,
        "new_relationship_registration_accuracy": round(new_reg_hits / len(new_type_cases), 4),
        "new_synapse_memory_retrieval_accuracy": round(new_mem_retrieval_hits / len(new_type_cases), 4),
        "new_intent_association_accuracy": round(new_intent_map_hits / len(new_type_cases), 4),
        "new_type_details": new_type_details,
    }


# ---------------------------------------------------------------------------
# Main Comprehensive Benchmark Orchestrator
# ---------------------------------------------------------------------------
def main() -> int:
    # 0. Pre-benchmark snapshot hashes & integrity verification
    pre_hashes = {
        "state_sha256": sha256_file(STATE_PATH),
        "memory_sha256": sha256_file(MEM_PATH),
        "intent_map_sha256": sha256_file(IMAP_PATH),
    }

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    gt_list = json.loads(GT_PATH.read_text(encoding="utf-8"))["ground_truth"]
    gt_by_id = {g["question_id"]: g for g in gt_list}

    # Measure cold initialization & model loading
    t_load0 = time.perf_counter_ns()
    node_repo, dyn_reg, syn_repos, _, _ = load_ibd_state(STATE_PATH)
    syn_mem = SynapseMemory(registry=dyn_reg, storage_path=MEM_PATH)
    intent_map = IntentSynapseMap(registry=dyn_reg, storage_path=IMAP_PATH)
    state_load_ms = round((time.perf_counter_ns() - t_load0) / 1_000_000.0, 3)

    rss_before_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    t_ai0 = time.perf_counter_ns()
    local_ai = LocalSynapseAI(synapse_memory=syn_mem, model_id=DEFAULT_MODEL_ID)
    model_cold_load_ms = round((time.perf_counter_ns() - t_ai0) / 1_000_000.0, 3)
    rss_after_model_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    classifier = IntentClassifier(local_ai=local_ai)
    qry_engine = IBDQueryEngine(
        node_repo, dyn_reg, syn_repos,
        intent_synapse_map=intent_map,
        intent_classifier=classifier,
    )

    # Build Engine A unified baseline (bidirectional) & BM25 RAG retriever
    engine_a = EngineA(node_repo)
    engine_a_build_ms = round(
        engine_a.build_adjacency_list(syn_repos.all_synapses_iter(), include_reverse=True) / 1_000_000.0,
        4,
    )
    engine_b = EngineB(node_repo, syn_repos, dynamic_registry=dyn_reg)
    engine_c = EngineC(node_repo, syn_repos, dynamic_registry=dyn_reg)
    rag_retriever = BM25Retriever()

    # Pre-benchmark data integrity checks (Section 9)
    dup_nodes = 0
    seen_node_names: set[str] = set()
    for node in node_repo.all_nodes():
        low = node.canonical_name.lower()
        if low in seen_node_names:
            dup_nodes += 1
        seen_node_names.add(low)

    dup_syns = 0
    invalid_syn_refs = 0
    seen_triples: set[tuple[int, str, int]] = set()
    for syn in syn_repos.all_synapses_iter():
        if syn.source_id not in node_repo or syn.dest_id not in node_repo or syn.synapse_type not in dyn_reg:
            invalid_syn_refs += 1
        key = (syn.source_id, syn.synapse_type, syn.dest_id)
        if key in seen_triples:
            dup_syns += 1
        seen_triples.add(key)

    graph_trav_rows: list[dict[str, Any]] = []
    llm_comp_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []

    try:
        # 2 warm-up runs on MLX model & traversals
        for _ in range(2):
            _ = classifier.classify_query("What is the function of a crankshaft?")
            _ = local_ai.generate("Answer concisely.", "What is a piston?", max_tokens=24)

        total_nodes = len(node_repo)
        total_synapses = syn_repos.total_synapses()

        # Shared decoding prompt for LLM comparison (Experiments B & D)
        qa_sys_prompt = (
            "You are an automotive engineering assistant. Answer accurately and concisely using only "
            "factual engineering knowledge. If context is provided, cite the source filename(s)."
        )

        # Evaluate all 45 questions across Experiments A, B, D, and E
        for item in questions:
            qid = item["question_id"]
            question = item["question"]
            gt = gt_by_id[qid]

            # --- 1. Intent Classification & Set Union ---
            cls_res = classifier.classify_query(question)
            intents = (
                list(dict.fromkeys([*cls_res.all_intents, *FOUNDATIONAL_INTENTS[:5]]))
                if cls_res.fallback_used
                else cls_res.all_intents
            )

            t_ret0 = time.perf_counter_ns()
            _ = [intent_map.get_synapse_ids(i) for i in intents]
            syn_ret_ms = (time.perf_counter_ns() - t_ret0) / 1_000_000.0

            t_u0 = time.perf_counter_ns()
            active_set = intent_map.union_for_intents(intents)
            set_union_ms = (time.perf_counter_ns() - t_u0) / 1_000_000.0

            t_n0 = time.perf_counter_ns()
            anchors = qry_engine.resolve_query_nodes(question, entities=cls_res.entities, limit=2)
            node_ret_ms = (time.perf_counter_ns() - t_n0) / 1_000_000.0
            start_node = anchors[0].node_id if anchors else 1

            # --- 2. Experiment A: Graph Traversal Comparison (A1 vs A2 vs A3 Control, + Engine C) ---
            t_g0 = time.perf_counter_ns()
            active_repos = syn_repos.activate(active_set.synapse_names)
            view = VirtualGraphView(node_repo, active_repos)
            graph_const_ms = (time.perf_counter_ns() - t_g0) / 1_000_000.0

            active_syn_count = sum(len(r) for r in active_repos)
            active_syns_list = [s for r in active_repos for s in r.all_synapses()]
            ctrl_adj = AdjacencyControl(active_syns_list)

            # Warmup traversals (2 reps)
            for _ in range(GRAPH_WARMUP_REPS):
                engine_a.traverse(start_node, MAX_TRAV_DEPTH, mode="bfs", bidirectional=True)
                engine_a.traverse(start_node, MAX_TRAV_DEPTH, mode="dfs", bidirectional=True)
                engine_b.traverse(start_node, intents, MAX_TRAV_DEPTH, mode="bfs", bidirectional=True, precomputed_view=view)
                engine_b.traverse(start_node, intents, MAX_TRAV_DEPTH, mode="dfs", bidirectional=True, precomputed_view=view)
                ctrl_adj.traverse(start_node, MAX_TRAV_DEPTH, mode="bfs")
                ctrl_adj.traverse(start_node, MAX_TRAV_DEPTH, mode="dfs")
                engine_c.traverse(start_node, intents, MAX_TRAV_DEPTH, warm=True, explicit_synapse_types=active_set.synapse_names)

            # Measured repetitions (5 reps)
            a1_bfs_t, a1_dfs_t = [], []
            a2_bfs_t, a2_dfs_t = [], []
            a3_bfs_t, a3_dfs_t = [], []
            c_t = []
            res_a1_bfs = res_a1_dfs = res_a2_bfs = res_a2_dfs = res_a3_bfs = res_a3_dfs = res_c = None

            for _ in range(GRAPH_TRAV_REPS):
                res_a1_bfs = engine_a.traverse(start_node, MAX_TRAV_DEPTH, mode="bfs", bidirectional=True)
                a1_bfs_t.append(res_a1_bfs.traversal_ns / 1_000_000.0)
                res_a1_dfs = engine_a.traverse(start_node, MAX_TRAV_DEPTH, mode="dfs", bidirectional=True)
                a1_dfs_t.append(res_a1_dfs.traversal_ns / 1_000_000.0)

                res_a2_bfs = engine_b.traverse(start_node, intents, MAX_TRAV_DEPTH, mode="bfs", bidirectional=True, precomputed_view=view)
                a2_bfs_t.append(res_a2_bfs.traversal_ns / 1_000_000.0)
                res_a2_dfs = engine_b.traverse(start_node, intents, MAX_TRAV_DEPTH, mode="dfs", bidirectional=True, precomputed_view=view)
                a2_dfs_t.append(res_a2_dfs.traversal_ns / 1_000_000.0)

                res_a3_bfs = ctrl_adj.traverse(start_node, MAX_TRAV_DEPTH, mode="bfs")
                a3_bfs_t.append(res_a3_bfs["traversal_ms"])
                res_a3_dfs = ctrl_adj.traverse(start_node, MAX_TRAV_DEPTH, mode="dfs")
                a3_dfs_t.append(res_a3_dfs["traversal_ms"])

                res_c = engine_c.traverse(start_node, intents, MAX_TRAV_DEPTH, warm=True, explicit_synapse_types=active_set.synapse_names)
                c_t.append(res_c.traversal_ns / 1_000_000.0)

            assert res_a1_bfs and res_a1_dfs and res_a2_bfs and res_a2_dfs and res_a3_bfs and res_a3_dfs and res_c
            # Correctness check: A2 active graph == A3 control active graph
            assert res_a2_bfs.visited_nodes == res_a3_bfs["visited_nodes"]
            assert res_a2_dfs.visited_nodes == res_a3_dfs["visited_nodes"]

            mem_a1_kb = measure_peak_kb(lambda: engine_a.traverse(start_node, MAX_TRAV_DEPTH, mode="bfs", bidirectional=True))
            mem_a2_kb = measure_peak_kb(lambda: engine_b.traverse(start_node, intents, MAX_TRAV_DEPTH, mode="bfs", bidirectional=True, precomputed_view=view))
            mem_a3_kb = measure_peak_kb(lambda: ctrl_adj.traverse(start_node, MAX_TRAV_DEPTH, mode="bfs"))

            a1_bfs_med = statistics.median(a1_bfs_t)
            a2_bfs_med = statistics.median(a2_bfs_t)
            a3_bfs_med = statistics.median(a3_bfs_t)
            a1_dfs_med = statistics.median(a1_dfs_t)
            a2_dfs_med = statistics.median(a2_dfs_t)
            a3_dfs_med = statistics.median(a3_dfs_t)
            overhead_ms = cls_res.classification_ms + syn_ret_ms + set_union_ms + node_ret_ms + graph_const_ms

            graph_trav_rows.append({
                "question_id": qid,
                "domain": item["domain"],
                "classified_intents": "|".join(intents),
                "is_multi_intent": item["is_multi_intent"],
                "start_node_id": start_node,
                "total_nodes": total_nodes,
                "total_synapses": total_synapses,
                "active_synapse_types": len(active_repos),
                "active_synapse_count": active_syn_count,
                "a1_bfs_nodes": res_a1_bfs.nodes_visited,
                "a1_bfs_edges": res_a1_bfs.edges_examined,
                "a2_bfs_nodes": res_a2_bfs.nodes_visited,
                "a2_bfs_edges": res_a2_bfs.edges_examined,
                "a3_ctrl_bfs_nodes": res_a3_bfs["nodes_visited"],
                "a3_ctrl_bfs_edges": res_a3_bfs["edges_examined"],
                "a1_dfs_nodes": res_a1_dfs.nodes_visited,
                "a1_dfs_edges": res_a1_dfs.edges_examined,
                "a2_dfs_nodes": res_a2_dfs.nodes_visited,
                "a2_dfs_edges": res_a2_dfs.edges_examined,
                "a3_ctrl_dfs_nodes": res_a3_dfs["nodes_visited"],
                "a3_ctrl_dfs_edges": res_a3_dfs["edges_examined"],
                "engine_c_nodes": res_c.nodes_visited,
                "engine_c_cands_eval": res_c.candidates_evaluated,
                "engine_c_edges_followed": res_c.synapses_selected,
                "intent_classification_ms": round(cls_res.classification_ms, 3),
                "synapse_retrieval_ms": round(syn_ret_ms, 5),
                "set_union_ms": round(set_union_ms, 5),
                "node_retrieval_ms": round(node_ret_ms, 5),
                "graph_construction_ms": round(graph_const_ms, 5),
                "a3_ctrl_build_ms": round(ctrl_adj.build_ms, 5),
                "a1_bfs_trav_ms": round(a1_bfs_med, 5),
                "a2_bfs_trav_ms": round(a2_bfs_med, 5),
                "a3_ctrl_bfs_trav_ms": round(a3_bfs_med, 5),
                "a1_dfs_trav_ms": round(a1_dfs_med, 5),
                "a2_dfs_trav_ms": round(a2_dfs_med, 5),
                "a3_ctrl_dfs_trav_ms": round(a3_dfs_med, 5),
                "a2_bfs_end_to_end_ms": round(overhead_ms + a2_bfs_med, 3),
                "a2_dfs_end_to_end_ms": round(overhead_ms + a2_dfs_med, 3),
                "engine_c_trav_ms": round(statistics.median(c_t), 5),
                "a1_mem_kb": mem_a1_kb,
                "a2_mem_kb": mem_a2_kb,
                "a3_ctrl_mem_kb": mem_a3_kb,
                "bfs_synapse_reduction_pct": round(((res_a1_bfs.edges_examined - res_a2_bfs.edges_examined) / max(1, res_a1_bfs.edges_examined)) * 100.0, 2),
                "bfs_trav_speedup_A1_over_A2": round(a1_bfs_med / a2_bfs_med, 3) if a2_bfs_med > 0 else 0.0,
                "dfs_trav_speedup_A1_over_A2": round(a1_dfs_med / a2_dfs_med, 3) if a2_dfs_med > 0 else 0.0,
            })

            # --- 3. Experiment B & D: Three LLM Systems (Standard LLM vs BM25 RAG vs IBD + LLM) ---
            # System A: Standard LLM (no retrieval)
            t_sa0 = time.perf_counter_ns()
            sa_user = f"Question: {question}\nProvide a concise factual answer."
            sa_in_tok = local_ai.count_prompt_tokens(qa_sys_prompt, sa_user)
            sa_ans = local_ai.generate(qa_sys_prompt, sa_user, max_tokens=160)
            sa_out_tok = len(local_ai._runtime.tokenizer.encode(sa_ans)) if hasattr(local_ai._runtime, "tokenizer") else len(sa_ans.split())
            sa_total_ms = (time.perf_counter_ns() - t_sa0) / 1_000_000.0
            sa_scores = score_answer(sa_ans, [], [], gt, is_standalone_llm=True)

            # System B: Conventional BM25 RAG
            rag_hits, rag_ret_ms = rag_retriever.retrieve(question, top_k=5)
            rag_ctx_lines = [f"[{h['source']}] {h['text']}" for h in rag_hits]
            rag_user = (
                "Retrieved Document Chunks:\n"
                + ("\n".join(rag_ctx_lines) if rag_ctx_lines else "None")
                + f"\n\nQuestion: {question}\nAnswer concisely using ONLY the retrieved chunks and cite the source filenames."
            )
            rag_in_tok = local_ai.count_prompt_tokens(qa_sys_prompt, rag_user)
            t_sb0 = time.perf_counter_ns()
            sb_ans = local_ai.generate(qa_sys_prompt, rag_user, max_tokens=160)
            sb_gen_ms = (time.perf_counter_ns() - t_sb0) / 1_000_000.0
            sb_out_tok = len(local_ai._runtime.tokenizer.encode(sb_ans)) if hasattr(local_ai._runtime, "tokenizer") else len(sb_ans.split())
            sb_scores = score_answer(
                sb_ans,
                [h["text"] for h in rag_hits],
                [h["source"] for h in rag_hits],
                gt,
                is_standalone_llm=False,
            )

            # System C: IBD + LLM (use depth=2 structured active-graph facts + sources)
            t_ibd_ret0 = time.perf_counter_ns()
            ibd_bfs = engine_b.traverse(
                start_node, intents, LLM_CONTEXT_DEPTH, mode="bfs", bidirectional=True, precomputed_view=view
            )
            ibd_ret_ms = (time.perf_counter_ns() - t_ibd_ret0) / 1_000_000.0
            # Deduplicate traversed triples and prioritize direct anchor-node edges
            seen_sids: set[int] = set()
            anchor_edges: list[Synapse] = []
            hop2_edges: list[Synapse] = []
            for syn in ibd_bfs.traversed_edges:
                if syn.synapse_id in seen_sids:
                    continue
                seen_sids.add(syn.synapse_id)
                if syn.source_id == start_node or syn.dest_id == start_node:
                    anchor_edges.append(syn)
                else:
                    hop2_edges.append(syn)
            selected_syns = (anchor_edges + hop2_edges)[:20]
            ibd_fact_lines: list[str] = []
            ibd_sources: list[str] = []
            for syn in selected_syns:
                sn = node_repo.get_node(syn.source_id).canonical_name
                dn = node_repo.get_node(syn.dest_id).canonical_name
                meta = syn.metadata or {}
                src_tag = str(meta.get("source", "IBD_Graph"))
                ibd_sources.append(src_tag)
                ev = str(meta.get("evidence", ""))
                ibd_fact_lines.append(
                    f"[{src_tag}] {sn} --[{syn.synapse_type}]--> {dn}" + (f" (evidence: {ev})" if ev else "")
                )

            ibd_user = (
                f"Detected Intent(s): {', '.join(intents)}\n"
                "Retrieved IBD Graph Facts:\n"
                + ("\n".join(ibd_fact_lines) if ibd_fact_lines else "None")
                + f"\n\nQuestion: {question}\nAnswer concisely using ONLY the retrieved IBD graph facts and cite the source filenames."
            )
            ibd_in_tok = local_ai.count_prompt_tokens(qa_sys_prompt, ibd_user)
            t_sc0 = time.perf_counter_ns()
            sc_ans = local_ai.generate(qa_sys_prompt, ibd_user, max_tokens=160)
            sc_gen_ms = (time.perf_counter_ns() - t_sc0) / 1_000_000.0
            sc_out_tok = len(local_ai._runtime.tokenizer.encode(sc_ans)) if hasattr(local_ai._runtime, "tokenizer") else len(sc_ans.split())
            sc_scores = score_answer(
                sc_ans,
                ibd_fact_lines,
                ibd_sources,
                gt,
                is_standalone_llm=False,
            )

            for sys_name, ans, in_t, out_t, ret_t_ms, gen_t_ms, tot_t_ms, sc in (
                ("Standard_LLM", sa_ans, sa_in_tok, sa_out_tok, 0.0, sa_total_ms, sa_total_ms, sa_scores),
                ("Conventional_RAG_BM25", sb_ans, rag_in_tok, sb_out_tok, rag_ret_ms, sb_gen_ms, rag_ret_ms + sb_gen_ms, sb_scores),
                ("IBD_Graph_LLM", sc_ans, ibd_in_tok, sc_out_tok, overhead_ms + ibd_ret_ms, sc_gen_ms, overhead_ms + ibd_ret_ms + sc_gen_ms, sc_scores),
            ):
                llm_comp_rows.append({
                    "question_id": qid,
                    "domain": item["domain"],
                    "expected_intents": "|".join(item["expected_intents"]),
                    "system": sys_name,
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "retrieval_ms": round(ret_t_ms, 4),
                    "generation_ms": round(gen_t_ms, 3),
                    "end_to_end_ms": round(tot_t_ms, 3),
                    **sc,
                    "answer_preview": ans.replace("\n", " ")[:220],
                })

            # --- 4. Experiment E: Token Comparison (Query & End-to-End Context) ---
            full_vocab = syn_mem.get_all()
            full_vocab_sys = (
                f"Complete Synapse Vocabulary ({len(full_vocab)}): {', '.join(full_vocab)}\n"
                "Select relevant synapse types and classify intent."
            )
            full_vocab_in_tok = local_ai.count_prompt_tokens(full_vocab_sys, question)
            cls_in_tok = local_ai.count_prompt_tokens(
                "Classify query against the 15 foundational intents.", f"Q: {question}"
            )
            tok_red_rag_vs_ibd = (
                round(((rag_in_tok - ibd_in_tok) / rag_in_tok) * 100.0, 2) if rag_in_tok > 0 else 0.0
            )
            token_rows.append({
                "question_id": qid,
                "mode": "query_qa_pipeline",
                "ai_calls_standard_llm": 1,
                "ai_calls_rag": 1,
                "ai_calls_ibd": 2,
                "registered_synapses": len(syn_mem),
                "activated_synapses": len(active_repos),
                "full_vocab_baseline_tokens": full_vocab_in_tok,
                "intent_cls_minimal_tokens": cls_in_tok,
                "rag_context_input_tokens": rag_in_tok,
                "ibd_qa_input_tokens": ibd_in_tok,
                "ibd_end_to_end_input_tokens": cls_in_tok + ibd_in_tok,
                "standard_llm_input_tokens": sa_in_tok,
                "rag_output_tokens": sb_out_tok,
                "ibd_output_tokens": sc_out_tok,
                "standard_llm_output_tokens": sa_out_tok,
                "ibd_vs_rag_qa_input_reduction_pct": tok_red_rag_vs_ibd,
                "synapse_lookup_ms": round(syn_ret_ms + set_union_ms, 5),
                "ibd_total_ms": round(overhead_ms + ibd_ret_ms + sc_gen_ms, 3),
            })

            final_rows.append({
                "question_id": qid,
                "domain": item["domain"],
                "classified_intents": "|".join(intents),
                "intent_match_expected": int(bool(set(intents) & set(item["expected_intents"]))),
                "a1_bfs_edges": res_a1_bfs.edges_examined,
                "a2_bfs_edges": res_a2_bfs.edges_examined,
                "bfs_edge_reduction_pct": round(((res_a1_bfs.edges_examined - res_a2_bfs.edges_examined) / max(1, res_a1_bfs.edges_examined)) * 100.0, 2),
                "sa_accuracy": sa_scores["accuracy"],
                "rag_accuracy": sb_scores["accuracy"],
                "ibd_accuracy": sc_scores["accuracy"],
                "rag_groundedness": sb_scores["groundedness"],
                "ibd_groundedness": sc_scores["groundedness"],
                "rag_citation": sb_scores["citation_accuracy"],
                "ibd_citation": sc_scores["citation_accuracy"],
            })

        # --- Experiment E Part 2: Exact SynapseMemory Vocabulary Lookup Token Comparison ---
        vocab_probe_rows: list[dict[str, Any]] = []
        for subj, pred, obj in (
            ("Auxiliary Pump", "is mounted inside", "Engine Bay"),
            ("Thermal Overload", "is triggered by", "Blocked Radiator"),
            ("Cooling Module", "is composed of", "Radiator Core"),
            ("Fuel Injector", "atomizes", "Liquid Fuel"),
            ("Valve Lifter", "actuates", "Exhaust Valve"),
        ):
            t_m0 = time.perf_counter_ns()
            dec = local_ai.resolve_relationship(subj, pred, obj)
            mem_ms = (time.perf_counter_ns() - t_m0) / 1_000_000.0
            dec_red = round(((dec.full_vocabulary_input_tokens - dec.step2_input_tokens) / dec.full_vocabulary_input_tokens) * 100.0, 2)
            two_red = round(((dec.full_vocabulary_input_tokens - dec.memory_guided_input_tokens) / dec.full_vocabulary_input_tokens) * 100.0, 2)
            vocab_probe_rows.append({
                "predicate": pred,
                "action": dec.action,
                "resolved": dec.synapse_name,
                "candidates_retrieved": len(dec.memory_matches),
                "full_vocab_tokens": dec.full_vocabulary_input_tokens,
                "decision_step_tokens": dec.step2_input_tokens,
                "two_step_total_tokens": dec.memory_guided_input_tokens,
                "decision_step_reduction_pct": dec_red,
                "two_step_reduction_pct": two_red,
                "total_ms": round(mem_ms, 2),
            })

        # --- Experiment C: Knowledge Ingestion Quality ---
        ingestion_quality = evaluate_ingestion_quality(local_ai)

    finally:
        local_ai.close()

    # Post-benchmark immutability check (Section 9)
    post_hashes = {
        "state_sha256": sha256_file(STATE_PATH),
        "memory_sha256": sha256_file(MEM_PATH),
        "intent_map_sha256": sha256_file(IMAP_PATH),
    }
    state_unchanged = pre_hashes == post_hashes

    # Aggregate statistics
    def _agg_sys(sys_name: str) -> dict[str, Any]:
        sr = [r for r in llm_comp_rows if r["system"] == sys_name]
        return {
            "count": len(sr),
            "accuracy_pct": round(statistics.mean(r["accuracy"] for r in sr) * 100.0, 2),
            "exact_1_0_accuracy_pct": round((sum(1 for r in sr if r["accuracy"] == 1.0) / len(sr)) * 100.0, 2),
            "completeness_pct": round(statistics.mean(r["completeness"] for r in sr) * 100.0, 2),
            "groundedness_pct": round(statistics.mean(r["groundedness"] for r in sr) * 100.0, 2),
            "retrieval_precision_pct": round(statistics.mean(r["retrieval_precision"] for r in sr) * 100.0, 2),
            "retrieval_recall_pct": round(statistics.mean(r["retrieval_recall"] for r in sr) * 100.0, 2),
            "citation_accuracy_pct": round(statistics.mean(r["citation_accuracy"] for r in sr) * 100.0, 2),
            "median_input_tokens": round(statistics.median(r["input_tokens"] for r in sr), 1),
            "median_output_tokens": round(statistics.median(r["output_tokens"] for r in sr), 1),
            "median_retrieval_ms": round(statistics.median(r["retrieval_ms"] for r in sr), 3),
            "median_generation_ms": round(statistics.median(r["generation_ms"] for r in sr), 2),
            "median_end_to_end_ms": round(statistics.median(r["end_to_end_ms"] for r in sr), 2),
            "p95_end_to_end_ms": round(percentile([r["end_to_end_ms"] for r in sr], 95), 2),
        }

    graph_summary = {
        "queries": len(graph_trav_rows),
        "a1_bfs_median_trav_ms": round(statistics.median(r["a1_bfs_trav_ms"] for r in graph_trav_rows), 5),
        "a2_bfs_median_trav_ms": round(statistics.median(r["a2_bfs_trav_ms"] for r in graph_trav_rows), 5),
        "a3_ctrl_bfs_median_trav_ms": round(statistics.median(r["a3_ctrl_bfs_trav_ms"] for r in graph_trav_rows), 5),
        "a1_dfs_median_trav_ms": round(statistics.median(r["a1_dfs_trav_ms"] for r in graph_trav_rows), 5),
        "a2_dfs_median_trav_ms": round(statistics.median(r["a2_dfs_trav_ms"] for r in graph_trav_rows), 5),
        "a3_ctrl_dfs_median_trav_ms": round(statistics.median(r["a3_ctrl_dfs_trav_ms"] for r in graph_trav_rows), 5),
        "a2_bfs_median_end_to_end_ms": round(statistics.median(r["a2_bfs_end_to_end_ms"] for r in graph_trav_rows), 2),
        "a2_bfs_p95_end_to_end_ms": round(percentile([r["a2_bfs_end_to_end_ms"] for r in graph_trav_rows], 95), 2),
        "mean_a1_bfs_edges": round(statistics.mean(r["a1_bfs_edges"] for r in graph_trav_rows), 2),
        "mean_a2_bfs_edges": round(statistics.mean(r["a2_bfs_edges"] for r in graph_trav_rows), 2),
        "mean_bfs_synapse_reduction_pct": round(statistics.mean(r["bfs_synapse_reduction_pct"] for r in graph_trav_rows), 2),
        "mean_a1_dfs_edges": round(statistics.mean(r["a1_dfs_edges"] for r in graph_trav_rows), 2),
        "mean_a2_dfs_edges": round(statistics.mean(r["a2_dfs_edges"] for r in graph_trav_rows), 2),
        "engine_c_median_trav_ms": round(statistics.median(r["engine_c_trav_ms"] for r in graph_trav_rows), 5),
        "engine_c_mean_cands": round(statistics.mean(r["engine_c_cands_eval"] for r in graph_trav_rows), 2),
        "engine_c_mean_followed": round(statistics.mean(r["engine_c_edges_followed"] for r in graph_trav_rows), 2),
        "median_a1_mem_kb": round(statistics.median(r["a1_mem_kb"] for r in graph_trav_rows), 2),
        "median_a2_mem_kb": round(statistics.median(r["a2_mem_kb"] for r in graph_trav_rows), 2),
        "median_a3_ctrl_mem_kb": round(statistics.median(r["a3_ctrl_mem_kb"] for r in graph_trav_rows), 2),
    }

    summary = {
        "hardware_and_model": {
            "platform": platform.platform(),
            "processor": "Apple M5",
            "cpu_count": os.cpu_count(),
            "unified_memory_gb": 16,
            "python_version": platform.python_version(),
            "mlx_version": mx.__version__,
            "mlx_lm_version": mlx_lm.__version__,
            "mlx_device": str(mx.default_device()),
            "model_id": DEFAULT_MODEL_ID,
            "model_path": str(resolve_local_model_path(DEFAULT_MODEL_ID)),
            "quantization": "4-bit",
            "state_load_ms": state_load_ms,
            "model_cold_load_ms": model_cold_load_ms,
            "engine_a_adj_build_ms": engine_a_build_ms,
            "rag_bm25_build_ms": rag_retriever.index_build_ms,
            "rss_before_model_mb": round(rss_before_mb, 2),
            "rss_after_model_mb": round(rss_after_model_mb, 2),
            "model_rss_delta_mb": round(max(0.0, rss_after_model_mb - rss_before_mb), 2),
        },
        "dataset_snapshot": {
            "nodes": len(node_repo),
            "synapse_types": len(dyn_reg),
            "synapses": syn_repos.total_synapses(),
            "rag_chunks": len(rag_retriever.chunks),
            "evaluation_questions": len(questions),
        },
        "integrity_validation": {
            "pre_hashes": pre_hashes,
            "post_hashes": post_hashes,
            "state_unchanged_by_queries": state_unchanged,
            "duplicate_nodes_in_snapshot": dup_nodes,
            "duplicate_synapses_in_snapshot": dup_syns,
            "invalid_synapse_references": invalid_syn_refs,
            "intent_map_unresolved_entries": len(intent_map.unresolved_entries),
            "synapse_memory_synced": len(syn_mem) == len(dyn_reg),
        },
        "graph_traversal_summary": graph_summary,
        "llm_comparison_summary": {
            "Standard_LLM": _agg_sys("Standard_LLM"),
            "Conventional_RAG_BM25": _agg_sys("Conventional_RAG_BM25"),
            "IBD_Graph_LLM": _agg_sys("IBD_Graph_LLM"),
        },
        "ingestion_quality": ingestion_quality,
        "synapse_memory_token_probes": vocab_probe_rows,
        "graph_traversal_rows": graph_trav_rows,
        "llm_comparison_rows": llm_comp_rows,
        "token_comparison_rows": token_rows,
        "final_rows": final_rows,
    }

    # Save all required deliverable data files
    write_csv(BASE_DIR / "GRAPH_TRAVERSAL_RESULTS.csv", graph_trav_rows)
    write_csv(BASE_DIR / "LLM_COMPARISON_RESULTS.csv", llm_comp_rows)
    write_csv(BASE_DIR / "TOKEN_COMPARISON_RESULTS.csv", token_rows)
    write_csv(BASE_DIR / "FINAL_BENCHMARK_RESULTS.csv", final_rows)
    (BASE_DIR / "INGESTION_QUALITY_RESULTS.json").write_text(json.dumps(ingestion_quality, indent=2), encoding="utf-8")
    (BASE_DIR / "FINAL_BENCHMARK_RESULTS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== FINAL COMPREHENSIVE BENCHMARK COMPLETE ===")
    print("Integrity:", summary["integrity_validation"])
    print("Graph Traversal Summary:", json.dumps(graph_summary, indent=2))
    print("LLM Comparison Summary:", json.dumps(summary["llm_comparison_summary"], indent=2))
    print("Ingestion Quality:", json.dumps({k: v for k, v in ingestion_quality.items() if k != "new_type_details"}, indent=2))
    print("SynapseMemory Token Probes:", json.dumps(vocab_probe_rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
