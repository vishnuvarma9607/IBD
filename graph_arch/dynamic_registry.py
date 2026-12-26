"""Dynamic Synapse Registry: extensible relationship vocabulary with semantic overlap detection
and dynamic intent associations.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import re
from typing import Any, Callable, Iterable, Optional, Sequence

from .schema import (
    FOUNDATIONAL_INTENTS,
    INTENT_MAPPING,
    SYNAPSE_TYPES,
    SynapseTypeSpec,
)

# Curated semantic definitions, aliases, and inverses for the 67 foundational types.
_INITIAL_SYNAPSE_METADATA: dict[str, dict[str, Any]] = {
    "affects": {
        "definition": "Exerts an observable influence or change upon a target entity or property.",
        "aliases": ("influences", "impacts", "modifies"),
    },
    "belongs_to": {
        "definition": "Indicates membership or ownership of an entity within a broader group or category.",
        "aliases": ("member_of", "classified_under", "falls_under"),
    },
    "caused_by": {
        "definition": "Indicates an effect produced by an underlying causal agent or failure mode.",
        "aliases": ("results_from", "due_to", "triggered_by", "stemmed_from"),
        "inverse": "causes",
    },
    "causes": {
        "definition": "Directly brings about or initiates an effect, phenomenon, or state transition.",
        "aliases": ("triggers", "induces", "brings_about", "gives_rise_to"),
        "inverse": "caused_by",
    },
    "compared_with": {
        "definition": "Evaluates similarities or differences between two entities or specifications.",
        "aliases": ("contrasted_with", "benchmarked_against"),
    },
    "connected_to": {
        "definition": "Shares a direct physical, electrical, fluid, or logical coupling with another entity.",
        "aliases": ("coupled_to", "linked_to", "wired_to", "plumbed_to"),
    },
    "consists_of": {
        "definition": "Specifies the constituent elements or materials forming a whole assembly.",
        "aliases": ("composed_of", "is_composed_of", "made_of", "is_made_of", "made_up_of"),
    },
    "contains": {
        "definition": "Holds or encloses another entity, substance, or subassembly inside itself.",
        "aliases": ("holds", "encloses", "houses"),
    },
    "constrained_by": {
        "definition": "Restricted or bounded by an operating limit, rule, or engineering specification.",
        "aliases": ("limited_by", "bounded_by", "governed_by"),
    },
    "contributes_to": {
        "definition": "Partially assists in bringing about an outcome, state, or function.",
        "aliases": ("assists_in", "aids_in", "plays_role_in"),
    },
    "consumes": {
        "definition": "Depletes or uses up fuel, energy, current, or material during operation.",
        "aliases": ("draws", "depletes", "burns", "uses_up"),
    },
    "decreases": {
        "definition": "Reduces the magnitude, rate, level, or intensity of a target quantity or condition.",
        "aliases": ("reduces", "lowers", "diminishes", "drops"),
        "inverse": "increases",
    },
    "different_from": {
        "definition": "Exhibits distinct properties or behavior compared to another entity.",
        "aliases": ("differs_from", "distinct_from"),
        "inverse": "similar_to",
    },
    "enables": {
        "definition": "Makes a downstream function, process, or capability possible.",
        "aliases": ("allows", "facilitates", "permits"),
    },
    "exhibits": {
        "definition": "Displays or manifests a measurable symptom, behavior, or characteristic.",
        "aliases": ("displays", "shows", "manifests"),
    },
    "followed_by": {
        "definition": "Occurs sequentially immediately after another process step or event.",
        "aliases": ("succeeded_by", "comes_before"),
        "inverse": "precedes",
    },
    "found_in": {
        "definition": "Commonly observed or present within a given system, assembly, or environment.",
        "aliases": ("present_in", "observed_in"),
    },
    "greater_than": {
        "definition": "Exceeds another entity in a specified quantitative measurement.",
        "aliases": ("exceeds", "higher_than", "above"),
        "inverse": "less_than",
    },
    "has_attribute": {
        "definition": "Possesses a qualitative or descriptive attribute.",
        "aliases": ("carries_attribute",),
    },
    "has_category": {
        "definition": "Assigned to a domain taxonomy or engineering classification group.",
        "aliases": ("categorized_as", "typed_as"),
    },
    "has_characteristic": {
        "definition": "Characterized by a defining operational trait or behavior.",
        "aliases": ("characterized_by",),
    },
    "has_component": {
        "definition": "Includes a functional component as part of its engineered architecture.",
        "aliases": ("includes_component", "incorporates", "equipped_with"),
        "inverse": "part_of",
    },
    "has_definition": {
        "definition": "Formally defined by a concept explanation or specification.",
        "aliases": ("defined_as", "means"),
    },
    "has_feature": {
        "definition": "Possesses a distinctive structural or functional feature.",
        "aliases": ("features",),
    },
    "has_function": {
        "definition": "Assigned a primary operational role or engineered capability.",
        "aliases": ("functions_as", "role_is"),
    },
    "has_identity": {
        "definition": "Uniquely identified by a part number, code, or canonical identifier.",
        "aliases": ("identified_by", "designated_as"),
    },
    "has_part": {
        "definition": "Contains a structural or mechanical sub-part within an assembly.",
        "aliases": ("includes_part", "comprises"),
        "inverse": "part_of",
    },
    "has_property": {
        "definition": "Possesses a physical, chemical, electrical, or mechanical property.",
        "aliases": ("possesses_property",),
    },
    "has_purpose": {
        "definition": "Designed to fulfill an overarching engineering objective.",
        "aliases": ("purpose_is", "designed_for"),
    },
    "has_quantity": {
        "definition": "Associated with a measurable physical quantity or parameter.",
        "aliases": ("characterized_by_quantity",),
    },
    "has_step": {
        "definition": "Includes a discrete operational stage within a process or procedure.",
        "aliases": ("includes_step", "stage_is"),
    },
    "has_unit": {
        "definition": "Measured using a standard physical unit (e.g., V, A, kW, bar, rpm).",
        "aliases": ("expressed_in_unit", "unit_is"),
    },
    "has_value": {
        "definition": "Takes a numeric or nominal parameter value.",
        "aliases": ("rated_at", "equals_value", "operates_at"),
    },
    "increases": {
        "definition": "Raises the magnitude, rate, pressure, or level of a target parameter.",
        "aliases": ("raises", "boosts", "elevates", "amplifies"),
        "inverse": "decreases",
    },
    "instance_of": {
        "definition": "Concrete exemplar or specific realization of a general class.",
        "aliases": ("example_of", "exemplifies"),
    },
    "intended_for": {
        "definition": "Engineered specifically for a target operating context or duty.",
        "aliases": ("meant_for", "targeted_at"),
    },
    "interacts_with": {
        "definition": "Exchanges forces, signals, fluids, or energy bidirectionally with another entity.",
        "aliases": ("communicates_with", "interfaces_with", "engages_with"),
    },
    "is_a": {
        "definition": "Taxonomic specialization linking a specific entity to its parent concept.",
        "aliases": ("is_an", "type_of", "kind_of"),
    },
    "leads_to": {
        "definition": "Progresses toward or culminates in a subsequent state or consequence.",
        "aliases": ("culminates_in", "progresses_to"),
    },
    "less_than": {
        "definition": "Falls below another entity in a specified quantitative measurement.",
        "aliases": ("below", "lower_than", "under"),
        "inverse": "greater_than",
    },
    "lives_in": {
        "definition": "Resides or persists natively inside a host environment.",
        "aliases": ("resides_in",),
    },
    "located_in": {
        "definition": "Physically mounted, installed, or positioned inside a host assembly or zone.",
        "aliases": ("mounted_in", "is_mounted_in", "installed_in", "positioned_in", "housed_in", "situated_in"),
    },
    "maintains": {
        "definition": "Preserves a stable operating condition, clearance, or state over time.",
        "aliases": ("sustains", "preserves", "keeps"),
    },
    "matches_feature": {
        "definition": "Corresponds to a diagnostic signature or reference feature pattern.",
        "aliases": ("corresponds_to_feature",),
    },
    "measured_by": {
        "definition": "Quantified or observed via a specific sensor, gauge, or instrument.",
        "aliases": ("sensed_by", "quantified_by", "detected_by"),
    },
    "occurs_in": {
        "definition": "Takes place physically or temporally within a system or phase.",
        "aliases": ("happens_in", "takes_place_in"),
    },
    "occurs_under": {
        "definition": "Takes place when specific boundary or operating conditions hold.",
        "aliases": ("happens_under", "triggered_under"),
    },
    "part_of": {
        "definition": "Structural or functional constituent belonging to a larger parent assembly.",
        "aliases": ("component_of", "subassembly_of", "belongs_to_assembly"),
        "inverse": "has_part",
    },
    "per_unit": {
        "definition": "Normalized ratio relative to a base unit of time, distance, mass, or volume.",
        "aliases": ("normalized_per",),
    },
    "performs": {
        "definition": "Executes an action, mechanical task, or operational routine.",
        "aliases": ("executes", "carries_out"),
    },
    "performs_function": {
        "definition": "Delivers a designated engineering function within a system.",
        "aliases": ("fulfills_function", "serves_function"),
    },
    "precedes": {
        "definition": "Occurs sequentially prior to another stage or event.",
        "aliases": ("comes_before", "prior_to"),
        "inverse": "followed_by",
    },
    "produces": {
        "definition": "Generates an output such as torque, pressure, heat, voltage, or exhaust.",
        "aliases": ("generates", "outputs", "yields", "delivers"),
    },
    "related_to": {
        "definition": "Shares a general domain association with another concept or component.",
        "aliases": ("associated_with",),
    },
    "requires": {
        "definition": "Depends on a prerequisite component, input, power supply, or condition to operate.",
        "aliases": ("needs", "depends_on", "relies_on", "requires_input"),
    },
    "requires_amount": {
        "definition": "Demands a specified quantitative volume, mass, voltage, or torque.",
        "aliases": ("needs_amount", "requires_quantity"),
    },
    "results_in": {
        "definition": "Produces a direct downstream outcome or consequence.",
        "aliases": ("ends_in", "yields_outcome"),
    },
    "serves_to": {
        "definition": "Operates in order to achieve a specific engineering purpose.",
        "aliases": ("acts_to", "works_to"),
    },
    "shares_property": {
        "definition": "Possesses an identical or equivalent physical property with another entity.",
        "aliases": ("has_same_property_as",),
    },
    "similar_to": {
        "definition": "Resembles another entity in structure, mechanism, or behavior.",
        "aliases": ("resembles", "analogous_to"),
        "inverse": "different_from",
    },
    "subclass_of": {
        "definition": "Represents a narrower engineering subtype of a parent class.",
        "aliases": ("subtype_of", "specializes"),
    },
    "supports": {
        "definition": "Mechanically bears load for or functionally assists another component.",
        "aliases": ("bears", "reinforces", "backs_up"),
    },
    "transfers_to": {
        "definition": "Conveys energy, heat, fluid, torque, or electrical signal from source to target.",
        "aliases": ("transmits_to", "delivers_to", "conveys_to", "sends_to", "routes_to"),
    },
    "transforms_into": {
        "definition": "Converts one form of energy, state, or substance into another.",
        "aliases": ("converts_into", "converts_to", "changes_into"),
    },
    "used_for": {
        "definition": "Applied for accomplishing a particular engineering task or operation.",
        "aliases": ("utilized_for", "employed_for"),
    },
    "uses_material": {
        "definition": "Fabricated from or consumes a specified engineering material or fluid.",
        "aliases": ("made_from_material", "utilizes_material"),
    },
    "uses_tool": {
        "definition": "Requires a diagnostic or service tool to execute a maintenance procedure.",
        "aliases": ("requires_tool", "serviced_with"),
    },
}

# Directional/antonym pairs that must never be conflated by fuzzy overlap detection
_DIRECTIONAL_INCOMPATIBLE_PAIRS: frozenset[frozenset[str]] = frozenset({
    frozenset({"causes", "caused_by"}),
    frozenset({"has_part", "part_of"}),
    frozenset({"has_component", "part_of"}),
    frozenset({"precedes", "followed_by"}),
    frozenset({"increases", "decreases"}),
    frozenset({"greater_than", "less_than"}),
    frozenset({"similar_to", "different_from"}),
})

_STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "to", "for", "from", "by", "with", "into",
    "on", "at", "as", "is", "are", "was", "be", "being", "been", "or", "and",
    "entity", "target", "source", "another", "other", "specified", "certain",
})

_WORD_SYNONYMS: dict[str, str] = {
    "trigger": "cause",
    "triggers": "cause",
    "triggered": "cause",
    "induce": "cause",
    "induces": "cause",
    "inside": "in",
    "produce": "generate",
    "produces": "generate",
    "generates": "generate",
    "transmit": "transfer",
    "transmits": "transfer",
    "convey": "transfer",
    "conveys": "transfer",
    "deliver": "transfer",
    "delivers": "transfer",
    "route": "transfer",
    "routes": "transfer",
    "convert": "transform",
    "converts": "transform",
    "mount": "locate",
    "mounted": "locate",
    "install": "locate",
    "installed": "locate",
    "house": "locate",
    "housed": "locate",
    "position": "locate",
    "positioned": "locate",
    "compose": "consist",
    "composed": "consist",
    "comprise": "part",
    "comprises": "part",
    "rely": "require",
    "relies": "require",
    "depend": "require",
    "depends": "require",
    "need": "require",
    "needs": "require",
    "boost": "increase",
    "boosts": "increase",
    "raise": "increase",
    "raises": "increase",
    "elevate": "increase",
    "reduce": "decrease",
    "reduces": "decrease",
    "lower": "decrease",
    "lowers": "decrease",
    "diminish": "decrease",
    "sense": "measure",
    "senses": "measure",
    "sensed": "measure",
    "detect": "measure",
    "detects": "measure",
    "couple": "connect",
    "coupled": "connect",
    "link": "connect",
    "linked": "connect",
    "interface": "interact",
    "interfaces": "interact",
    "communicate": "interact",
    "communicates": "interact",
}


def normalize_synapse_name(name: str) -> str:
    """Normalize a relationship phrase into canonical snake_case."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned


def _stem_token(tok: str) -> str:
    if tok in _WORD_SYNONYMS:
        return _WORD_SYNONYMS[tok]
    if len(tok) > 4 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokenize_semantics(text: str) -> set[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    out: set[str] = set()
    for t in raw_tokens:
        if t in _STOPWORDS:
            continue
        out.add(_stem_token(t))
    return out


def _char_trigrams(text: str) -> set[str]:
    s = f"_{normalize_synapse_name(text)}_"
    if len(s) < 3:
        return {s}
    return {s[i : i + 3] for i in range(len(s) - 2)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class DynamicSynapseRegistry:
    """Extensible relationship type registry with zero hard cap on type count."""

    def __init__(self, seed_initial_67: bool = True) -> None:
        self._types: dict[str, SynapseTypeSpec] = {}
        self._id_to_canonical: dict[str, str] = {}
        self._alias_to_canonical: dict[str, str] = {}
        self._intent_index: dict[str, list[str]] = {
            intent: [] for intent in FOUNDATIONAL_INTENTS
        }
        self._next_seq: int = 1
        self._version: int = 1
        self._on_register_callbacks: list[Callable[[str], None]] = []

        if seed_initial_67:
            self._seed_initial_types()

    def _seed_initial_types(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        # Build reverse map from initial INTENT_MAPPING so order/priority is preserved
        type_to_intents: dict[str, list[str]] = {st: [] for st in SYNAPSE_TYPES}
        for intent, stypes in INTENT_MAPPING.items():
            for st in stypes:
                if st in type_to_intents and intent not in type_to_intents[st]:
                    type_to_intents[st].append(intent)

        for st in SYNAPSE_TYPES:
            meta = _INITIAL_SYNAPSE_METADATA.get(st, {})
            spec = SynapseTypeSpec(
                type_id=f"syn_type_{self._next_seq:04d}",
                canonical_name=st,
                semantic_definition=meta.get(
                    "definition", f"Foundational relationship type '{st}'."
                ),
                aliases=tuple(meta.get("aliases", ())),
                source_constraints=("*",),
                dest_constraints=("*",),
                applicable_intents=tuple(type_to_intents.get(st) or ("RELATIONSHIP",)),
                inverse_relationship=meta.get("inverse"),
                version=1,
                created_at=now,
                source_and_evidence={
                    "source": "IBD_Foundational_67_Vocabulary",
                    "evidence": "Initial canonical synapse vocabulary",
                    "origin": "foundational",
                },
                validation_status="validated",
            )
            self._next_seq += 1
            self._types[st] = spec
            self._id_to_canonical[spec.type_id] = st
            self._alias_to_canonical[st] = st
            for alias in spec.aliases:
                norm_alias = normalize_synapse_name(alias)
                if norm_alias and norm_alias not in self._alias_to_canonical:
                    self._alias_to_canonical[norm_alias] = st

        # Preserve exact INTENT_MAPPING ordering first for the 15 foundational intents
        for intent, stypes in INTENT_MAPPING.items():
            bucket = self._intent_index.setdefault(intent, [])
            for st in stypes:
                if st in self._types and st not in bucket:
                    bucket.append(st)

    @property
    def version(self) -> int:
        return self._version

    def __len__(self) -> int:
        return len(self._types)

    def __contains__(self, name: str) -> bool:
        return self.resolve_name(name) is not None

    def register_listener(self, callback: Callable[[str], None]) -> None:
        self._on_register_callbacks.append(callback)

    def resolve_name(self, name_or_alias: str) -> Optional[str]:
        """Resolve an exact canonical name or registered alias."""
        norm = normalize_synapse_name(name_or_alias)
        if norm in self._types:
            return norm
        return self._alias_to_canonical.get(norm)

    def get(self, name_or_alias: str) -> Optional[SynapseTypeSpec]:
        canonical = self.resolve_name(name_or_alias)
        return self._types.get(canonical) if canonical else None

    def get_by_id(self, type_id: str) -> Optional[SynapseTypeSpec]:
        canonical = self._id_to_canonical.get(type_id)
        return self._types.get(canonical) if canonical else None

    def resolve_id(self, name_or_alias_or_id: str) -> Optional[str]:
        if name_or_alias_or_id in self._id_to_canonical:
            return name_or_alias_or_id
        spec = self.get(name_or_alias_or_id)
        return spec.type_id if spec is not None else None

    def list_types(self, include_unvalidated: bool = False) -> list[SynapseTypeSpec]:
        if include_unvalidated:
            return list(self._types.values())
        return [t for t in self._types.values() if t.validation_status == "validated"]

    def all_canonical_names(self) -> tuple[str, ...]:
        return tuple(self._types.keys())

    def get_types_for_intent(self, intent: str) -> tuple[str, ...]:
        key = intent.strip().upper()
        return tuple(self._intent_index.get(key, ()))

    def get_types_for_intents(self, intents: Sequence[str]) -> tuple[str, ...]:
        """Dynamically resolve ordered unique synapse types across one or more intents."""
        seen: set[str] = set()
        ordered: list[str] = []
        for intent in intents:
            for st in self._intent_index.get(intent.strip().upper(), ()):
                if st not in seen:
                    seen.add(st)
                    ordered.append(st)
        return tuple(ordered)

    def get_intent_mappings(self) -> dict[str, tuple[str, ...]]:
        return {intent: tuple(types) for intent, types in self._intent_index.items()}

    def check_semantic_overlap(
        self,
        candidate_name: str,
        semantic_definition: str = "",
        aliases: Iterable[str] = (),
        threshold: float = 0.68,
    ) -> tuple[Optional[str], float, str]:
        """Check whether candidate_name duplicates or overlaps an existing synapse type.

        Returns (matched_canonical_name_or_None, similarity_score, reason).
        """
        norm = normalize_synapse_name(candidate_name)
        if not norm:
            return None, 0.0, "empty_name"

        # 1. Exact canonical or alias match
        if norm in self._types:
            return norm, 1.0, "exact_canonical_match"
        if norm in self._alias_to_canonical:
            return self._alias_to_canonical[norm], 0.98, "exact_alias_match"

        for a in aliases:
            na = normalize_synapse_name(a)
            if na in self._types:
                return na, 0.96, f"alias_matches_existing:{na}"
            if na in self._alias_to_canonical:
                hit = self._alias_to_canonical[na]
                return hit, 0.95, f"alias_matches_alias_of:{hit}"

        # 2. Stemmed name & synonym equivalence (e.g. "is_composed_of" vs "consists_of")
        cand_name_tokens = _tokenize_semantics(norm.replace("_", " "))
        cand_def_tokens = _tokenize_semantics(semantic_definition)
        cand_trigrams = _char_trigrams(norm)

        best_match: Optional[str] = None
        best_score = 0.0
        best_reason = "no_overlap"

        for cname, spec in self._types.items():
            if frozenset({norm, cname}) in _DIRECTIONAL_INCOMPATIBLE_PAIRS:
                continue

            # Compare against canonical name and each alias
            target_variants = (cname,) + spec.aliases
            max_variant_sim = 0.0
            for var in target_variants:
                var_tokens = _tokenize_semantics(var.replace("_", " "))
                if cand_name_tokens and var_tokens and cand_name_tokens == var_tokens:
                    return cname, 0.93, f"stemmed_synonym_match:{var}"
                tok_sim = _jaccard(cand_name_tokens, var_tokens)
                tri_sim = _jaccard(cand_trigrams, _char_trigrams(var))
                var_sim = 0.65 * tok_sim + 0.35 * tri_sim
                if var_sim > max_variant_sim:
                    max_variant_sim = var_sim

            def_sim = 0.0
            if cand_def_tokens:
                spec_def_tokens = _tokenize_semantics(spec.semantic_definition)
                def_sim = _jaccard(cand_def_tokens, spec_def_tokens)

            combined = (
                0.70 * max_variant_sim + 0.30 * def_sim
                if cand_def_tokens
                else max_variant_sim
            )
            if combined > best_score:
                best_score = combined
                best_match = cname
                best_reason = f"semantic_overlap(name_sim={max_variant_sim:.2f},def_sim={def_sim:.2f})"

        if best_match is not None and best_score >= threshold:
            return best_match, round(best_score, 4), best_reason
        return None, round(best_score, 4), "distinct_relationship"

    def validate_proposal(
        self,
        canonical_name: str,
        semantic_definition: str,
        applicable_intents: Sequence[str],
        aliases: Sequence[str] = (),
        allow_overlap: bool = False,
        require_intents: bool = True,
    ) -> tuple[bool, str, Optional[str]]:
        """Validate a proposed synapse type. Returns (is_valid, message, reuse_canonical)."""
        norm = normalize_synapse_name(canonical_name)
        if not norm or not re.match(r"^[a-z][a-z0-9_]*$", norm):
            return False, f"Invalid canonical synapse name: '{canonical_name}'", None
        if len(semantic_definition.strip()) < 10:
            return False, "Semantic definition must be at least 10 characters.", None
        if require_intents and not applicable_intents:
            return False, "At least one applicable intent is required.", None

        if not allow_overlap:
            matched, score, reason = self.check_semantic_overlap(
                norm, semantic_definition=semantic_definition, aliases=aliases
            )
            if matched is not None:
                return (
                    False,
                    f"Duplicate/overlapping relationship ({reason}, score={score}); reuse '{matched}'.",
                    matched,
                )

        return True, "validated", None

    def register_type(
        self,
        canonical_name: str,
        semantic_definition: str,
        applicable_intents: Sequence[str],
        aliases: Sequence[str] = (),
        source_constraints: Sequence[str] = ("*",),
        dest_constraints: Sequence[str] = ("*",),
        inverse_relationship: Optional[str] = None,
        source_and_evidence: Optional[dict[str, Any]] = None,
        validation_status: str = "validated",
        allow_overlap: bool = False,
    ) -> tuple[SynapseTypeSpec, bool]:
        """Register a new synapse type or reuse an existing semantically equivalent one.

        Returns (SynapseTypeSpec, created_new_bool).
        """
        norm = normalize_synapse_name(canonical_name)
        is_valid, msg, reuse = self.validate_proposal(
            norm,
            semantic_definition=semantic_definition,
            applicable_intents=applicable_intents,
            aliases=aliases,
            allow_overlap=allow_overlap,
            require_intents=(validation_status != "pending_validation"),
        )
        if not is_valid:
            if reuse is not None:
                # Reuse existing type and ensure any novel non-conflicting alias is recorded
                existing = self._types[reuse]
                norm_intents = tuple(i.strip().upper() for i in applicable_intents if i.strip())
                self._bind_intents(reuse, norm_intents)
                if norm != reuse and norm not in self._alias_to_canonical:
                    self._alias_to_canonical[norm] = reuse
                    updated_aliases = existing.aliases + (norm,)
                    existing.aliases = updated_aliases
                    existing.version += 1
                    self._version += 1
                return existing, False
            raise ValueError(msg)

        norm_aliases = tuple(
            dict.fromkeys(
                a_norm
                for a in aliases
                if (a_norm := normalize_synapse_name(a)) and a_norm != norm
            )
        )
        norm_intents = tuple(dict.fromkeys(i.strip().upper() for i in applicable_intents if i.strip()))
        now = datetime.now(timezone.utc).isoformat()
        spec = SynapseTypeSpec(
            type_id=f"syn_type_{self._next_seq:04d}",
            canonical_name=norm,
            semantic_definition=semantic_definition.strip(),
            aliases=norm_aliases,
            source_constraints=tuple(source_constraints) or ("*",),
            dest_constraints=tuple(dest_constraints) or ("*",),
            applicable_intents=norm_intents,
            inverse_relationship=(
                normalize_synapse_name(inverse_relationship)
                if inverse_relationship
                else None
            ),
            version=1,
            created_at=now,
            source_and_evidence=source_and_evidence or {},
            validation_status=validation_status,
        )
        self._next_seq += 1
        self._types[norm] = spec
        self._id_to_canonical[spec.type_id] = norm
        self._alias_to_canonical[norm] = norm
        for alias in norm_aliases:
            if alias not in self._alias_to_canonical:
                self._alias_to_canonical[alias] = norm
        self._bind_intents(norm, norm_intents)
        self._version += 1

        for cb in self._on_register_callbacks:
            cb(norm)

        return spec, True

    def _bind_intents(self, canonical_name: str, intents: Sequence[str]) -> None:
        for intent in intents:
            key = intent.strip().upper()
            bucket = self._intent_index.setdefault(key, [])
            if canonical_name not in bucket:
                bucket.append(canonical_name)

    def add_intent_association(self, canonical_name: str, intent: str) -> None:
        resolved = self.resolve_name(canonical_name)
        if resolved is None:
            raise KeyError(f"Unknown synapse type: {canonical_name}")
        spec = self._types[resolved]
        key = intent.strip().upper()
        if key not in spec.applicable_intents:
            spec.applicable_intents = spec.applicable_intents + (key,)
            spec.version += 1
            self._version += 1
        self._bind_intents(resolved, (key,))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self._version,
            "next_seq": self._next_seq,
            "types": [asdict(spec) for spec in self._types.values()],
            "intent_index": {k: list(v) for k, v in self._intent_index.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DynamicSynapseRegistry":
        reg = cls(seed_initial_67=False)
        reg._version = int(data.get("version", 1))
        reg._next_seq = int(data.get("next_seq", 1))
        for raw in data.get("types", []):
            spec = SynapseTypeSpec(
                type_id=raw["type_id"],
                canonical_name=raw["canonical_name"],
                semantic_definition=raw["semantic_definition"],
                aliases=tuple(raw.get("aliases", ())),
                source_constraints=tuple(raw.get("source_constraints", ("*",))),
                dest_constraints=tuple(raw.get("dest_constraints", ("*",))),
                applicable_intents=tuple(raw.get("applicable_intents", ("RELATIONSHIP",))),
                inverse_relationship=raw.get("inverse_relationship"),
                version=int(raw.get("version", 1)),
                created_at=raw.get("created_at", ""),
                source_and_evidence=dict(raw.get("source_and_evidence", {})),
                validation_status=raw.get("validation_status", "validated"),
            )
            reg._types[spec.canonical_name] = spec
            reg._id_to_canonical[spec.type_id] = spec.canonical_name
            reg._alias_to_canonical[spec.canonical_name] = spec.canonical_name
            for alias in spec.aliases:
                reg._alias_to_canonical[alias] = spec.canonical_name

        for intent in FOUNDATIONAL_INTENTS:
            reg._intent_index.setdefault(intent, [])
        for intent, types in data.get("intent_index", {}).items():
            reg._intent_index[intent] = [t for t in types if t in reg._types]
        return reg
