"""Deterministic benchmark dataset generator across Small (10k), Medium (50k), Large (100k)."""

from dataclasses import dataclass
import random
from typing import Any

from .repositories import SynapseRepositoryRegistry, UniversalNodeRepository
from .schema import INTENT_MAPPING, SYNAPSE_TYPES, SYNAPSE_TYPE_SET, Node, Synapse

DATASET_SIZES: dict[str, int] = {
    "Small": 10_000,
    "Medium": 50_000,
    "Large": 100_000,
}

BENCHMARK_INTENTS: tuple[str, ...] = (
    "DEFINITION",
    "COMPOSITION",
    "FUNCTION",
    "CAUSE",
    "PROCESS",
    "RELATIONSHIP",
    "LOCATION",
)

DEFAULT_MAX_DEPTH = 4


@dataclass(slots=True)
class QuerySpec:
    intent: str
    source_node: int
    max_depth: int
    expected_targets: frozenset[int]
    primary_target: int


@dataclass
class GeneratedDataset:
    name: str
    num_nodes: int
    seed: int
    node_repo: UniversalNodeRepository
    raw_synapses: list[Synapse]
    queries: list[QuerySpec]
    tier_counts: dict[str, int]
    synapse_type_counts: dict[str, int]

    def build_registry(self, build_indexes: bool = True) -> SynapseRepositoryRegistry:
        registry = SynapseRepositoryRegistry()
        registry.bulk_load(self.raw_synapses, build_indexes=build_indexes)
        return registry


def generate_dataset(
    name: str,
    num_nodes: int,
    seed: int = 42,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> GeneratedDataset:
    """Generate a deterministic, realistic multi-relational graph dataset."""
    rng = random.Random(seed + num_nodes)
    node_repo = UniversalNodeRepository()
    raw_synapses: list[Synapse] = []

    domains = (
        "biology",
        "systems",
        "physics",
        "chemistry",
        "computing",
        "medicine",
        "economics",
        "engineering",
    )

    # Assign realistic node tiers:
    # ~5% disconnected, ~25% sparse, ~65% normal, ~5% hubs
    tiers: list[str] = []
    tier_counts = {"disconnected": 0, "sparse": 0, "normal": 0, "hub": 0}
    connected_pool: list[int] = []
    hub_nodes: list[int] = []
    normal_nodes: list[int] = []

    nodes_batch: list[Node] = []
    for nid in range(num_nodes):
        r = rng.random()
        if r < 0.05:
            tier = "disconnected"
        elif r < 0.30:
            tier = "sparse"
            connected_pool.append(nid)
        elif r < 0.95:
            tier = "normal"
            connected_pool.append(nid)
            normal_nodes.append(nid)
        else:
            tier = "hub"
            connected_pool.append(nid)
            hub_nodes.append(nid)

        tier_counts[tier] += 1
        tiers.append(tier)
        nodes_batch.append(
            Node(
                node_id=nid,
                core_knowledge=f"entity_{nid}",
                sub_information=domains[nid % len(domains)],
                metadata={"tier": tier, "domain": domains[nid % len(domains)]},
            )
        )

    node_repo.bulk_load(nodes_batch)

    synapse_id = 0
    synapse_type_counts: dict[str, int] = {st: 0 for st in SYNAPSE_TYPES}
    num_connected = len(connected_pool)
    num_hubs = len(hub_nodes)
    num_types = len(SYNAPSE_TYPES)

    # Slight realistic skew across the 67 synapse types while ensuring all 67 are well-populated
    type_weights = [1.0 + (idx % 5) * 0.25 for idx in range(num_types)]
    weighted_types = rng.choices(SYNAPSE_TYPES, weights=type_weights, k=4096)
    wt_len = len(weighted_types)

    # Generate background synapses for connected nodes
    for nid in connected_pool:
        tier = tiers[nid]
        if tier == "sparse":
            deg = rng.randint(1, 3)
        elif tier == "normal":
            deg = rng.randint(8, 16)
        else:  # hub
            deg = rng.randint(40, 80)

        for e_idx in range(deg):
            # Prefer hubs slightly as destinations to create realistic small-world & multi-path structure
            if num_hubs > 0 and rng.random() < 0.20:
                dest = hub_nodes[rng.randrange(num_hubs)]
            else:
                dest = connected_pool[rng.randrange(num_connected)]
            if dest == nid:
                dest = connected_pool[(rng.randrange(num_connected - 1) + 1) % num_connected]

            if tier == "hub" and e_idx < num_types:
                # Ensure hubs span many distinct synapse types
                stype = SYNAPSE_TYPES[(nid + e_idx) % num_types]
            else:
                stype = weighted_types[(synapse_id + e_idx) % wt_len]

            weight = round(0.2 + rng.random() * 1.3, 4)
            # Keep metadata lightweight on background edges (None uses default priority=1.0)
            meta: dict[str, Any] | None = (
                {"priority": round(0.5 + rng.random() * 0.7, 3)}
                if (synapse_id & 3) == 0
                else None
            )

            raw_synapses.append(
                Synapse(
                    synapse_id=synapse_id,
                    source_id=nid,
                    dest_id=dest,
                    synapse_type=stype,
                    weight=weight,
                    metadata=meta,
                )
            )
            synapse_type_counts[stype] += 1
            synapse_id += 1

    # Add controlled multi-path diamonds and intent-relevant subgraphs for each benchmark intent.
    # Source nodes keep all their background synapses across unrelated types (fair comparison).
    queries: list[QuerySpec] = []
    # Pick deterministic source nodes from normal_nodes (spaced across the graph)
    stride = max(1, len(normal_nodes) // (len(BENCHMARK_INTENTS) + 2))

    for q_idx, intent in enumerate(BENCHMARK_INTENTS):
        src = normal_nodes[(q_idx + 1) * stride % len(normal_nodes)]
        valid_types = [t for t in INTENT_MAPPING[intent] if t in SYNAPSE_TYPE_SET]
        primary_type = valid_types[0]
        secondary_type = valid_types[1] if len(valid_types) > 1 else valid_types[0]
        tertiary_type = valid_types[2] if len(valid_types) > 2 else primary_type

        # Build a controlled multi-path intent subgraph of depth `max_depth` from `src`:
        # - One high-priority/high-weight primary chain: src -> n1 -> n2 -> ... -> target
        # - Additional alternate paths / diamond branches using secondary/tertiary intent types
        chain_nodes: list[int] = [src]
        used_in_chain = {src}
        for step in range(max_depth):
            while True:
                cand = normal_nodes[rng.randrange(len(normal_nodes))]
                if cand not in used_in_chain:
                    used_in_chain.add(cand)
                    chain_nodes.append(cand)
                    break

        # Primary high-score path
        for step in range(max_depth):
            u = chain_nodes[step]
            v = chain_nodes[step + 1]
            stype = primary_type if step % 2 == 0 else secondary_type
            raw_synapses.append(
                Synapse(
                    synapse_id=synapse_id,
                    source_id=u,
                    dest_id=v,
                    synapse_type=stype,
                    weight=1.85,
                    metadata={"priority": 1.8, "planted_intent": intent},
                )
            )
            synapse_type_counts[stype] += 1
            synapse_id += 1

        # Add multiple paths (diamond shortcuts / parallel intent branches)
        expected_targets = {chain_nodes[-1], chain_nodes[-2]}
        for step in range(max_depth - 1):
            u = chain_nodes[step]
            alt_mid = normal_nodes[rng.randrange(len(normal_nodes))]
            while alt_mid in used_in_chain:
                alt_mid = normal_nodes[rng.randrange(len(normal_nodes))]
            used_in_chain.add(alt_mid)
            v_next = chain_nodes[step + 2]

            for a, b, st in (
                (u, alt_mid, secondary_type),
                (alt_mid, v_next, tertiary_type),
            ):
                raw_synapses.append(
                    Synapse(
                        synapse_id=synapse_id,
                        source_id=a,
                        dest_id=b,
                        synapse_type=st,
                        weight=0.95,
                        metadata={"priority": 0.9, "planted_intent": intent},
                    )
                )
                synapse_type_counts[st] += 1
                synapse_id += 1

        queries.append(
            QuerySpec(
                intent=intent,
                source_node=src,
                max_depth=max_depth,
                expected_targets=frozenset(expected_targets),
                primary_target=chain_nodes[-1],
            )
        )

    return GeneratedDataset(
        name=name,
        num_nodes=num_nodes,
        seed=seed,
        node_repo=node_repo,
        raw_synapses=raw_synapses,
        queries=queries,
        tier_counts=tier_counts,
        synapse_type_counts=synapse_type_counts,
    )
