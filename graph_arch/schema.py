"""Core schema definitions: 67 synapse types, 15 intent mappings, Node and Synapse models."""

from dataclasses import dataclass, field
from typing import Any, Optional

SYNAPSE_TYPES: tuple[str, ...] = (
    "affects",
    "belongs_to",
    "caused_by",
    "causes",
    "compared_with",
    "connected_to",
    "consists_of",
    "contains",
    "constrained_by",
    "contributes_to",
    "consumes",
    "decreases",
    "different_from",
    "enables",
    "exhibits",
    "followed_by",
    "found_in",
    "greater_than",
    "has_attribute",
    "has_category",
    "has_characteristic",
    "has_component",
    "has_definition",
    "has_feature",
    "has_function",
    "has_identity",
    "has_part",
    "has_property",
    "has_purpose",
    "has_quantity",
    "has_step",
    "has_unit",
    "has_value",
    "increases",
    "instance_of",
    "intended_for",
    "interacts_with",
    "is_a",
    "leads_to",
    "less_than",
    "lives_in",
    "located_in",
    "maintains",
    "matches_feature",
    "measured_by",
    "occurs_in",
    "occurs_under",
    "part_of",
    "per_unit",
    "performs",
    "performs_function",
    "precedes",
    "produces",
    "related_to",
    "requires",
    "requires_amount",
    "results_in",
    "serves_to",
    "shares_property",
    "similar_to",
    "subclass_of",
    "supports",
    "transfers_to",
    "transforms_into",
    "used_for",
    "uses_material",
    "uses_tool",
)

SYNAPSE_TYPE_SET: frozenset[str] = frozenset(SYNAPSE_TYPES)

INTENT_MAPPING: dict[str, tuple[str, ...]] = {
    "DEFINITION": (
        "is_a",
        "has_definition",
        "has_property",
        "has_characteristic",
        "belongs_to",
    ),
    "IDENTIFICATION": (
        "has_feature",
        "exhibits",
        "matches_feature",
        "instance_of",
        "has_identity",
        "similar_to",
    ),
    "DESCRIPTION": (
        "has_property",
        "has_characteristic",
        "has_part",
        "has_attribute",
        "located_in",
        "performs_function",
    ),
    "CLASSIFICATION": (
        "is_a",
        "instance_of",
        "subclass_of",
        "belongs_to",
        "has_category",
    ),
    "COMPOSITION": (
        "has_part",
        "part_of",
        "has_component",
        "consists_of",
        "contains",
    ),
    "FUNCTION": (
        "has_function",
        "performs",
        "used_for",
        "enables",
        "produces",
        "maintains",
    ),
    "PURPOSE": (
        "has_purpose",
        "intended_for",
        "serves_to",
        "enables",
        "contributes_to",
    ),
    "CAUSE": (
        "causes",
        "contributes_to",
        "leads_to",
        "results_in",
        "caused_by",
        "depends_on",
    ),
    "EFFECT": (
        "causes",
        "results_in",
        "leads_to",
        "affects",
        "increases",
        "decreases",
    ),
    "PROCESS": (
        "has_step",
        "precedes",
        "followed_by",
        "requires",
        "consumes",
        "produces",
        "transforms_into",
        "occurs_under",
    ),
    "COMPARISON": (
        "compared_with",
        "similar_to",
        "different_from",
        "has_property",
        "has_value",
        "greater_than",
        "less_than",
        "shares_property",
    ),
    "RELATIONSHIP": (
        "related_to",
        "connected_to",
        "interacts_with",
        "depends_on",
        "part_of",
        "supports",
        "transfers_to",
    ),
    "LOCATION": (
        "located_in",
        "found_in",
        "occurs_in",
        "lives_in",
        "contains",
        "part_of",
    ),
    "PROCEDURE": (
        "has_step",
        "precedes",
        "followed_by",
        "requires",
        "uses_tool",
        "uses_material",
        "produces",
        "constrained_by",
    ),
    "QUANTITY": (
        "has_quantity",
        "has_value",
        "has_unit",
        "measured_by",
        "requires_amount",
        "depends_on",
        "per_unit",
    ),
}


FOUNDATIONAL_INTENTS: tuple[str, ...] = tuple(INTENT_MAPPING.keys())


@dataclass(slots=True)
class Node:
    """Universal node entity. Intentionally stores zero synapse/edge references."""

    node_id: int
    core_knowledge: str
    sub_information: str
    metadata: dict[str, Any] = field(default_factory=dict)
    canonical_name: str = ""
    category: str = "General"
    provenance: dict[str, Any] = field(default_factory=dict)
    validation_status: str = "validated"

    def __post_init__(self) -> None:
        if not self.canonical_name:
            self.canonical_name = self.core_knowledge


@dataclass(slots=True)
class SynapseTypeSpec:
    """Metadata and semantic specification for an extensible synapse relationship type."""

    type_id: str
    canonical_name: str
    semantic_definition: str
    aliases: tuple[str, ...] = ()
    source_constraints: tuple[str, ...] = ("*",)
    dest_constraints: tuple[str, ...] = ("*",)
    applicable_intents: tuple[str, ...] = ("RELATIONSHIP",)
    inverse_relationship: Optional[str] = None
    version: int = 1
    created_at: str = ""
    source_and_evidence: dict[str, Any] = field(default_factory=dict)
    validation_status: str = "validated"


@dataclass(slots=True, frozen=True)
class Synapse:
    """Typed directional relationship stored externally in per-type repositories."""

    synapse_id: int
    source_id: int
    dest_id: int
    synapse_type: str
    weight: float = 1.0
    metadata: Optional[dict[str, Any]] = None


def validate_intent_mappings() -> dict[str, Any]:
    """Validate that all 67 canonical synapse types appear in at least one intent mapping."""
    if len(SYNAPSE_TYPES) != 67 or len(SYNAPSE_TYPE_SET) != 67:
        raise ValueError(f"Expected 67 unique synapse types, got {len(SYNAPSE_TYPE_SET)}")
    if len(INTENT_MAPPING) != 15:
        raise ValueError(f"Expected 15 intent categories, got {len(INTENT_MAPPING)}")

    mapped_types: set[str] = set()
    for types in INTENT_MAPPING.values():
        mapped_types.update(types)

    missing_from_intents = sorted(SYNAPSE_TYPE_SET - mapped_types)
    if missing_from_intents:
        raise ValueError(
            f"Synapse types missing from all intent mappings: {missing_from_intents}"
        )

    unregistered_in_intents = sorted(mapped_types - SYNAPSE_TYPE_SET)
    return {
        "synapse_type_count": len(SYNAPSE_TYPES),
        "intent_count": len(INTENT_MAPPING),
        "all_67_covered": True,
        "missing_from_intents": missing_from_intents,
        "unregistered_mapping_entries": unregistered_in_intents,
    }
