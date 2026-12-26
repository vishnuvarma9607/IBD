"""Command-line interface for IBD (Intent-Based Dynamic Graph System).

Supports:
  ingest <document>
  ask <question>
  show-synapse-types
  show-intent-mappings
  show-node <node_id>
  show-synapses <node_id>
  explain-traversal <question>
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

from graph_arch.intent_synapse_map import IntentSynapseMap
from graph_arch.query import (
    QueryResponse,
    create_automotive_ibd_system,
    load_ibd_state,
    save_ibd_state,
)
from graph_arch.synapse_memory import SynapseMemory

DEFAULT_STATE_PATH = Path(__file__).resolve().parent / ".ibd_state.json"
DEFAULT_MEMORY_PATH = Path(__file__).resolve().parent / ".ibd_synapse_memory.json"
DEFAULT_INTENT_MAP_PATH = Path(__file__).resolve().parent / ".ibd_intent_synapse_map.json"


def _memory_path_for(state_path: Path) -> Path:
    if state_path == DEFAULT_STATE_PATH:
        return DEFAULT_MEMORY_PATH
    return state_path.with_suffix(".synapse_memory.json")


def _intent_map_path_for(state_path: Path) -> Path:
    if state_path == DEFAULT_STATE_PATH:
        return DEFAULT_INTENT_MAP_PATH
    return state_path.with_suffix(".intent_synapse_map.json")


def _load_or_init(state_path: Path, reset: bool = False):
    mem_path = _memory_path_for(state_path)
    imap_path = _intent_map_path_for(state_path)
    if reset:
        if mem_path.exists():
            mem_path.unlink()
        if imap_path.exists():
            imap_path.unlink()
    if reset or not state_path.exists():
        node_repo, dyn_reg, syn_repos, ing, qry = create_automotive_ibd_system()
        save_ibd_state(state_path, node_repo, dyn_reg, syn_repos)
    else:
        node_repo, dyn_reg, syn_repos, ing, qry = load_ibd_state(state_path)
    syn_mem = SynapseMemory(registry=dyn_reg, storage_path=mem_path)
    intent_map = IntentSynapseMap(registry=dyn_reg, storage_path=imap_path)
    ing.synapse_memory = syn_mem
    ing.intent_synapse_map = intent_map
    qry.intent_synapse_map = intent_map
    return node_repo, dyn_reg, syn_repos, ing, qry, syn_mem, intent_map


def _resolve_node_arg(node_repo, node_arg: str):
    try:
        nid = int(node_arg)
        node = node_repo.get_node(nid)
        if node is not None:
            return node
    except ValueError:
        pass
    return node_repo.get_by_name(node_arg)


def _print_query_response(resp: QueryResponse, explain: bool = False) -> None:
    print(f"Question: {resp.question}")
    print(
        f"Detected Intent(s): {', '.join(resp.detected_intents)} "
        f"(confidence={resp.intent_confidence:.2f}, fallback_used={resp.fallback_used})"
    )
    print(
        f"Activated Synapse Types ({len(resp.activated_synapse_types)}): "
        f"{', '.join(resp.activated_synapse_types)}"
    )

    if resp.anchor_nodes:
        anchors = ", ".join(f"[{n['node_id']}] {n['canonical_name']}" for n in resp.anchor_nodes)
        print(f"Anchor Node(s): {anchors}")
    else:
        print("Anchor Node(s): None matched in Universal Node Repository")

    print(f"\nRetrieved Nodes ({len(resp.retrieved_nodes)}):")
    for n in resp.retrieved_nodes:
        print(f"  - [{n['node_id']}] {n['canonical_name']} ({n['category']})")

    print(f"\nRelationships Traversed (Forward, {len(resp.relationships_traversed)}):")
    for rel in resp.relationships_traversed:
        print(
            f"  - [{rel['source_id']}] {rel['source_name']} "
            f"--[{rel['synapse_type']}]--> "
            f"[{rel['dest_id']}] {rel['dest_name']} (w={rel['weight']})"
        )

    if resp.reverse_relationships:
        print(f"\nIncoming Relationships (Reverse Index, {len(resp.reverse_relationships)}):")
        for rel in resp.reverse_relationships:
            print(
                f"  - [{rel['source_id']}] {rel['source_name']} "
                f"--[{rel['synapse_type']}]--> "
                f"[{rel['dest_id']}] {rel['dest_name']} (w={rel['weight']})"
            )

    print("\nTraversal Path (Engine C Best-Synapse Selection):")
    for step in resp.traversal_path:
        if step["synapse_type"] is None:
            print(f"  - Start: [{step['from_id']}] {step['from_name']} (no outgoing active edges)")
        else:
            print(
                f"  - Step {step['step']}: [{step['from_id']}] {step['from_name']} "
                f"--[{step['synapse_type']}]--> "
                f"[{step['to_id']}] {step['to_name']} (w={step['weight']})"
            )

    print(f"\nSupporting Sources ({len(resp.supporting_sources)}):")
    for src in resp.supporting_sources[:15]:
        print(f"  - [{src['source']}] {src['evidence']}")

    if explain:
        print("\nTraversal Explanation & Engine Metrics:")
        print(f"  Engine B (Intent-Filtered BFS): {resp.engine_b_metrics}")
        print(f"  Engine C (Greedy Best-Synapse): {resp.engine_c_metrics}")
        if resp.engine_a_comparison is not None:
            print(f"  Engine A (Unfiltered BFS Baseline): {resp.engine_a_comparison}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ibd-cli",
        description="IBD Automotive Engineering Knowledge System CLI",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help="Path to persisted IBD knowledge state JSON file.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset state file from the initial Automotive Engineering seed.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a text, Markdown, or JSON document.")
    p_ingest.add_argument("document", help="Path to document file (or raw string if --raw).")
    p_ingest.add_argument("--format", default="auto", choices=["auto", "text", "markdown", "json"])
    p_ingest.add_argument("--raw", action="store_true", help="Treat argument as inline text instead of file path.")
    p_ingest.add_argument("--source", default=None, help="Optional source label.")
    p_ingest.add_argument(
        "--use-local-ai",
        action="store_true",
        help="Use the local Apple Silicon MLX model connected to SynapseMemory.",
    )

    p_ask = sub.add_parser("ask", help="Query the IBD knowledge graph.")
    p_ask.add_argument("question", help="Natural language engineering question.")
    p_ask.add_argument("--depth", type=int, default=3, help="Max traversal depth.")
    p_ask.add_argument("--mode", default="bfs", choices=["bfs", "dfs"], help="Traversal algorithm.")
    p_ask.add_argument("--bidirectional", action="store_true", help="Traverse both outgoing and incoming edges.")
    p_ask.add_argument("--use-local-ai", action="store_true", help="Classify intent using local Qwen2.5-3B MLX.")

    sub.add_parser("show-synapse-types", help="List all registered synapse relationship types.")
    sub.add_parser("show-intent-mappings", help="Show persistent IntentSynapseMap ID & name sets.")

    p_node = sub.add_parser("show-node", help="Inspect a node from UniversalNodeRepository.")
    p_node.add_argument("node_id", help="Node ID (or canonical node name).")

    p_syns = sub.add_parser("show-synapses", help="Show forward and reverse synapses for a node.")
    p_syns.add_argument("node_id", help="Node ID (or canonical node name).")

    p_explain = sub.add_parser("explain-traversal", help="Query and explain traversal across engines.")
    p_explain.add_argument("question", help="Natural language engineering question.")
    p_explain.add_argument("--depth", type=int, default=3, help="Max traversal depth.")
    p_explain.add_argument("--mode", default="bfs", choices=["bfs", "dfs"], help="Traversal algorithm.")
    p_explain.add_argument("--bidirectional", action="store_true", help="Traverse both outgoing and incoming edges.")
    p_explain.add_argument("--use-local-ai", action="store_true", help="Classify intent using local Qwen2.5-3B MLX.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    node_repo, dyn_reg, syn_repos, ing_engine, qry_engine, syn_mem, intent_map = _load_or_init(
        args.state, reset=args.reset
    )

    if args.command == "ingest":
        local_ai = None
        if args.use_local_ai:
            from graph_arch.intent_classifier import IntentClassifier
            from graph_arch.local_ai import LocalSynapseAI
            local_ai = LocalSynapseAI(synapse_memory=syn_mem)
            ing_engine.local_ai = local_ai
            ing_engine.intent_classifier = IntentClassifier(local_ai)

        try:
            if args.raw:
                report = ing_engine.ingest(
                    args.document,
                    fmt=args.format,
                    source_name=args.source or "cli_inline_input",
                    default_category="Automotive",
                )
            else:
                doc_path = Path(args.document)
                if not doc_path.exists():
                    print(f"Error: Document not found: {doc_path}", file=sys.stderr)
                    return 1
                report = ing_engine.ingest_file(
                    doc_path,
                    fmt=args.format,
                    source_name=args.source,
                    default_category="Automotive",
                )
        finally:
            if local_ai is not None:
                local_ai.close()

        save_ibd_state(args.state, node_repo, dyn_reg, syn_repos)
        syn_mem.save()
        intent_map.save()
        if args.as_json:
            print(json.dumps(asdict(report), indent=2))
        else:
            print(f"Ingested '{report.source}' ({report.fmt}):")
            print(f"  Chunks processed: {report.chunks_processed}")
            print(f"  Entities extracted: {report.entities_extracted} (created={report.nodes_created}, deduplicated={report.nodes_reused_dedup})")
            print(f"  Relationships stored: {report.synapses_stored}")
            print(f"  Reused synapse types ({len(report.reused_synapse_types)}): {', '.join(report.reused_synapse_types)}")
            print(f"  Newly registered synapse types ({len(report.newly_registered_synapse_types)}): {', '.join(report.newly_registered_synapse_types) or 'none'}")
            print(f"  Total nodes={len(node_repo)}, Total synapse types={len(dyn_reg)}, Total synapses={syn_repos.total_synapses()}, SynapseMemory={len(syn_mem)}")
        return 0

    if args.command in ("ask", "explain-traversal"):
        local_ai = None
        if args.use_local_ai:
            from graph_arch.intent_classifier import IntentClassifier
            from graph_arch.local_ai import LocalSynapseAI
            local_ai = LocalSynapseAI(synapse_memory=syn_mem)
            qry_engine.intent_classifier = IntentClassifier(local_ai)
        try:
            resp = qry_engine.ask(
                args.question,
                max_depth=args.depth,
                include_engine_a_baseline=(args.command == "explain-traversal"),
                traversal_mode=args.mode,
                bidirectional=args.bidirectional,
            )
        finally:
            if local_ai is not None:
                local_ai.close()
        if args.as_json:
            print(json.dumps(asdict(resp), indent=2))
        else:
            _print_query_response(resp, explain=(args.command == "explain-traversal"))
        return 0

    if args.command == "show-synapse-types":
        specs = dyn_reg.list_types(include_unvalidated=True)
        if args.as_json:
            print(json.dumps([asdict(s) for s in specs], indent=2))
        else:
            print(f"IBD Dynamic Synapse Registry (version={dyn_reg.version}, total_types={len(specs)}, repos={syn_repos.repository_count()}):")
            for s in specs:
                repo = syn_repos.get(s.canonical_name)
                count = len(repo) if repo is not None else 0
                origin = s.source_and_evidence.get("origin", "dynamic")
                print(
                    f"  [{s.type_id}] {s.canonical_name} (count={count}, v{s.version}, "
                    f"status={s.validation_status}, origin={origin}) -> intents={list(s.applicable_intents)}"
                )
        return 0

    if args.command == "show-intent-mappings":
        detailed = intent_map.all_mappings_detailed()
        if args.as_json:
            print(json.dumps({
                "intent_synapse_sets": detailed,
                "resolutions": [r for r in intent_map.resolution_log if r.get("status") != "exact_canonical"],
                "unresolved": intent_map.unresolved_entries,
            }, indent=2))
        else:
            print(f"IBD Persistent IntentSynapseMap ({len(detailed)} intents, registry v{dyn_reg.version}):")
            for intent, items in detailed.items():
                formatted = ", ".join(f"{it['type_id']}:{it['canonical_name']}" for it in items)
                print(f"  {intent} ({len(items)}): {formatted}")
            notes = [r for r in intent_map.resolution_log if r.get("status") != "exact_canonical"]
            if notes:
                print("\nMapping Resolution Notes:")
                for n in notes:
                    print(f"  - [{n['intent']}] {n['entry']} -> {n['resolved_name']} ({n['resolved_id']}): {n.get('explanation', '')}")
        return 0

    if args.command == "show-node":
        node = _resolve_node_arg(node_repo, args.node_id)
        if node is None:
            print(f"Error: Node '{args.node_id}' not found.", file=sys.stderr)
            return 1
        data: dict[str, Any] = {
            "node_id": node.node_id,
            "canonical_name": node.canonical_name,
            "category": node.category,
            "core_knowledge": node.core_knowledge,
            "sub_information": node.sub_information,
            "metadata": node.metadata,
            "provenance": node.provenance,
            "validation_status": node.validation_status,
            "stores_embedded_synapses": hasattr(node, "synapses") or hasattr(node, "edges"),
        }
        if args.as_json:
            print(json.dumps(data, indent=2))
        else:
            for k, v in data.items():
                print(f"  {k}: {v}")
        return 0

    if args.command == "show-synapses":
        node = _resolve_node_arg(node_repo, args.node_id)
        if node is None:
            print(f"Error: Node '{args.node_id}' not found.", file=sys.stderr)
            return 1
        outgoing: list[dict[str, Any]] = []
        incoming: list[dict[str, Any]] = []
        for stype in syn_repos.registered_types():
            repo = syn_repos.get(stype)
            if repo is None or len(repo) == 0:
                continue
            for syn in repo.get_outgoing(node.node_id):
                dst = node_repo.get_node(syn.dest_id)
                outgoing.append({
                    "synapse_id": syn.synapse_id,
                    "synapse_type": syn.synapse_type,
                    "dest_id": syn.dest_id,
                    "dest_name": dst.canonical_name if dst else str(syn.dest_id),
                    "weight": syn.weight,
                    "metadata": syn.metadata or {},
                })
            for syn in repo.get_incoming(node.node_id):
                src = node_repo.get_node(syn.source_id)
                incoming.append({
                    "synapse_id": syn.synapse_id,
                    "synapse_type": syn.synapse_type,
                    "source_id": syn.source_id,
                    "source_name": src.canonical_name if src else str(syn.source_id),
                    "weight": syn.weight,
                    "metadata": syn.metadata or {},
                })

        if args.as_json:
            print(json.dumps({"node_id": node.node_id, "canonical_name": node.canonical_name, "outgoing": outgoing, "incoming": incoming}, indent=2))
        else:
            print(f"Synapses for [{node.node_id}] {node.canonical_name}:")
            print(f"  Outgoing ({len(outgoing)}):")
            for o in outgoing:
                print(f"    --[{o['synapse_type']}]--> [{o['dest_id']}] {o['dest_name']} (id={o['synapse_id']}, w={o['weight']})")
            print(f"  Incoming ({len(incoming)}):")
            for inc in incoming:
                print(f"    <--[{inc['synapse_type']}]-- [{inc['source_id']}] {inc['source_name']} (id={inc['synapse_id']}, w={inc['weight']})")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
