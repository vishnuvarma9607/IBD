"""AI-Assisted Knowledge Ingestion Engine for IBD.

Supports Plain Text, Markdown, and JSON ingestion through a 10-stage pipeline:
Raw Information -> Semantic Chunking -> Entity Extraction -> Node Resolution
-> Relationship Extraction -> Synapse Classification -> Registry Lookup
-> Existing-Type Reuse or New-Type Proposal -> Validation -> Repository Storage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Optional

from .dynamic_registry import DynamicSynapseRegistry, normalize_synapse_name
from .repositories import SynapseRepositoryRegistry, UniversalNodeRepository
from .schema import Synapse

if TYPE_CHECKING:
    from .intent_classifier import IntentClassifier
    from .intent_synapse_map import IntentSynapseMap
    from .local_ai import LocalSynapseAI
    from .synapse_memory import SynapseMemory


@dataclass(slots=True)
class SemanticChunk:
    chunk_id: int
    text: str
    section: str
    source: str
    fmt: str


@dataclass(slots=True)
class ExtractedTriple:
    subject: str
    subject_category: str
    predicate_phrase: str
    obj: str
    obj_category: str
    evidence: str
    source: str
    weight: float = 1.0
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SynapseProposal:
    raw_phrase: str
    canonical_name: str
    semantic_definition: str
    applicable_intents: tuple[str, ...]
    aliases: tuple[str, ...]
    source_constraints: tuple[str, ...]
    dest_constraints: tuple[str, ...]
    inverse_relationship: Optional[str]
    source_and_evidence: dict[str, Any]


@dataclass
class IngestionReport:
    source: str
    fmt: str
    chunks_processed: int = 0
    entities_extracted: int = 0
    nodes_created: int = 0
    nodes_reused_dedup: int = 0
    relationships_extracted: int = 0
    synapses_stored: int = 0
    reused_synapse_types: list[str] = field(default_factory=list)
    newly_registered_synapse_types: list[str] = field(default_factory=list)
    rejected_proposals: list[dict[str, str]] = field(default_factory=list)
    stage_log: list[str] = field(default_factory=list)
    ai_consultations: list[dict[str, Any]] = field(default_factory=list)


# Curated semantic templates for domain-relevant predicates when no existing type matches
_NEW_TYPE_KNOWLEDGE: dict[str, dict[str, Any]] = {
    "cools": {
        "definition": "Removes thermal energy from a target component or fluid to maintain safe operating temperature.",
        "intents": ("FUNCTION", "PURPOSE", "EFFECT"),
        "aliases": ("removes_heat_from", "chills"),
        "source_constraints": ("Component", "System", "Fluid"),
        "dest_constraints": ("Component", "System", "Fluid"),
        "inverse": "cooled_by",
    },
    "lubricates": {
        "definition": "Delivers a protective fluid film between moving mechanical surfaces to reduce friction and wear.",
        "intents": ("FUNCTION", "PURPOSE", "PROCESS"),
        "aliases": ("reduces_friction_in",),
        "source_constraints": ("Fluid", "Component", "System"),
        "dest_constraints": ("Component", "Assembly"),
        "inverse": "lubricated_by",
    },
    "actuates": {
        "definition": "Mechanically, hydraulically, or electrically drives a downstream mechanism into physical motion.",
        "intents": ("FUNCTION", "CAUSE", "PROCESS"),
        "aliases": ("drives_mechanism", "engages_actuator"),
        "source_constraints": ("Component", "Fluid", "System"),
        "dest_constraints": ("Component",),
        "inverse": "actuated_by",
    },
    "pressurizes": {
        "definition": "Raises static or dynamic fluid/gas pressure within a downstream chamber or hydraulic circuit.",
        "intents": ("FUNCTION", "EFFECT", "PROCESS"),
        "aliases": ("builds_pressure_in", "compresses_fluid_for"),
        "source_constraints": ("Component", "System"),
        "dest_constraints": ("Fluid", "Component", "System"),
        "inverse": "pressurized_by",
    },
    "charges": {
        "definition": "Replenishes stored electrical energy inside an electrochemical battery or capacitive storage unit.",
        "intents": ("FUNCTION", "PROCESS", "EFFECT"),
        "aliases": ("recharges", "replenishes_energy_of"),
        "source_constraints": ("Component", "System"),
        "dest_constraints": ("Component", "System"),
        "inverse": "charged_by",
    },
    "monitors": {
        "definition": "Continuously senses, observes, and reports operating state, telemetry, or fault diagnostics.",
        "intents": ("FUNCTION", "IDENTIFICATION", "QUANTITY"),
        "aliases": ("observes", "tracks_state_of", "supervises"),
        "source_constraints": ("Component", "System"),
        "dest_constraints": ("Component", "System", "Quantity", "Process"),
        "inverse": "monitored_by",
    },
    "regulates": {
        "definition": "Controls and stabilizes voltage, pressure, flow rate, or temperature within engineering bounds.",
        "intents": ("FUNCTION", "PROCESS", "EFFECT"),
        "aliases": ("controls", "modulates", "stabilizes"),
        "source_constraints": ("Component", "System"),
        "dest_constraints": ("Quantity", "Fluid", "Component", "System"),
        "inverse": "regulated_by",
    },
    "damps": {
        "definition": "Attenuates mechanical oscillation, shock energy, or vibration in a structural assembly.",
        "intents": ("FUNCTION", "EFFECT"),
        "aliases": ("dampens", "absorbs_oscillation_of"),
        "source_constraints": ("Component", "System"),
        "dest_constraints": ("Component", "System", "Phenomenon"),
        "inverse": "damped_by",
    },
    "filters": {
        "definition": "Separates and traps solid particulates or contaminants from a fluid or airflow stream.",
        "intents": ("FUNCTION", "PROCESS"),
        "aliases": ("purifies", "strains"),
        "source_constraints": ("Component",),
        "dest_constraints": ("Fluid", "Material"),
        "inverse": "filtered_by",
    },
    "ignites": {
        "definition": "Initiates rapid combustion of an air-fuel charge using high-voltage spark or compression heat.",
        "intents": ("CAUSE", "PROCESS", "FUNCTION"),
        "aliases": ("sparks_combustion_of", "fires"),
        "source_constraints": ("Component",),
        "dest_constraints": ("Material", "Process"),
        "inverse": "ignited_by",
    },
    "stores": {
        "definition": "Retains energy, fluid, charge, or diagnostic data for controlled later release or lookup.",
        "intents": ("FUNCTION", "COMPOSITION"),
        "aliases": ("accumulates", "holds_energy"),
        "source_constraints": ("Component", "System"),
        "dest_constraints": ("Quantity", "Material", "Fluid", "Concept"),
        "inverse": "stored_in",
    },
    "prevents": {
        "definition": "Inhibits or blocks an undesired failure mode, instability, or hazardous physical event.",
        "intents": ("EFFECT", "PURPOSE", "CAUSE"),
        "aliases": ("inhibits", "avoids", "mitigates"),
        "source_constraints": ("Component", "System", "Process"),
        "dest_constraints": ("Phenomenon", "Process"),
        "inverse": "prevented_by",
    },
}

# Ordered phrase-to-predicate rules for accurate linguistic extraction
_PHRASE_RULES: tuple[tuple[str, str], ...] = (
    # Existing 67-vocabulary exact/synonym phrases (reuse existing types!)
    ("is a type of", "is_a"),
    ("is a kind of", "is_a"),
    ("is an", "is_a"),
    ("is a", "is_a"),
    ("is composed of", "consists_of"),
    ("is made up of", "consists_of"),
    ("is made of", "consists_of"),
    ("consists of", "consists_of"),
    ("comprises", "consists_of"),
    ("is part of", "part_of"),
    ("is a component of", "part_of"),
    ("belongs to", "belongs_to"),
    ("includes component", "has_component"),
    ("has component", "has_component"),
    ("has part", "has_part"),
    ("includes", "has_part"),
    ("incorporates", "has_component"),
    ("contains", "contains"),
    ("houses", "contains"),
    ("encloses", "contains"),
    ("is mounted inside", "located_in"),
    ("is mounted in", "located_in"),
    ("is installed in", "located_in"),
    ("is positioned in", "located_in"),
    ("is housed in", "located_in"),
    ("is located in", "located_in"),
    ("located in", "located_in"),
    ("found in", "found_in"),
    ("occurs in", "occurs_in"),
    ("occurs under", "occurs_under"),
    ("is triggered by", "caused_by"),
    ("is caused by", "caused_by"),
    ("results from", "caused_by"),
    ("is due to", "caused_by"),
    ("causes", "causes"),
    ("triggers", "causes"),
    ("induces", "causes"),
    ("leads to", "leads_to"),
    ("results in", "results_in"),
    ("contributes to", "contributes_to"),
    ("depends on", "requires"),
    ("relies on", "requires"),
    ("requires", "requires"),
    ("needs", "requires"),
    ("is measured by", "measured_by"),
    ("is sensed by", "measured_by"),
    ("measured by", "measured_by"),
    ("transfers", "transfers_to"),
    ("transmits", "transfers_to"),
    ("delivers", "transfers_to"),
    ("routes", "transfers_to"),
    ("supplies", "transfers_to"),
    ("converts", "transforms_into"),
    ("transforms", "transforms_into"),
    ("produces", "produces"),
    ("generates", "produces"),
    ("consumes", "consumes"),
    ("draws", "consumes"),
    ("increases", "increases"),
    ("boosts", "increases"),
    ("raises", "increases"),
    ("decreases", "decreases"),
    ("reduces", "decreases"),
    ("lowers", "decreases"),
    ("precedes", "precedes"),
    ("is followed by", "followed_by"),
    ("followed by", "followed_by"),
    ("interacts with", "interacts_with"),
    ("communicates with", "interacts_with"),
    ("is connected to", "connected_to"),
    ("connected to", "connected_to"),
    ("coupled to", "connected_to"),
    ("supports", "supports"),
    ("maintains", "maintains"),
    ("enables", "enables"),
    ("used for", "used_for"),
    ("is used for", "used_for"),
    ("intended for", "intended_for"),
    ("serves to", "serves_to"),
    ("affects", "affects"),
    ("exhibits", "exhibits"),
    ("constrained by", "constrained_by"),
    ("is constrained by", "constrained_by"),
    # Domain-specific candidate phrases (resolved via DynamicSynapseRegistry)
    ("cools", "cools"),
    ("lubricates", "lubricates"),
    ("actuates", "actuates"),
    ("pressurizes", "pressurizes"),
    ("charges", "charges"),
    ("recharges", "charges"),
    ("monitors", "monitors"),
    ("controls the opening and closing of", "regulates"),
    ("regulates", "regulates"),
    ("controls", "regulates"),
    ("damps", "damps"),
    ("dampens", "damps"),
    ("filters", "filters"),
    ("ignites", "ignites"),
    ("stores", "stores"),
    ("prevents", "prevents"),
)

_LEADING_DETERMINERS = re.compile(
    r"^(?:the|a|an|this|that|these|those|each|every|its)\s+", re.IGNORECASE
)
_CATEGORY_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("system", "powertrain", "drivetrain", "circuit", "loop", "bus"), "System"),
    (("oil", "coolant", "fluid", "air", "fuel", "gas", "refrigerant"), "Fluid"),
    (("sensor", "pump", "valve", "motor", "inverter", "battery", "caliper", "rotor", "pad", "radiator", "thermostat", "piston", "crankshaft", "camshaft", "turbocharger", "alternator", "starter", "ecu", "converter", "charger", "strut", "spring", "absorber", "cylinder", "injector", "coil", "filter", "fan", "rack", "column", "harness", "differential", "transmission", "module"), "Component"),
    (("overheating", "lockup", "knock", "cavitation", "fade", "wear", "vibration", "friction", "heat", "combustion", "loss", "leak", "failure"), "Phenomenon"),
    (("braking", "cooling", "lubrication", "steering", "charging", "ignition", "compression", "modulation"), "Process"),
    (("voltage", "pressure", "temperature", "torque", "rpm", "power", "current", "capacity", "efficiency"), "Quantity"),
)


def _clean_entity_phrase(raw: str) -> str:
    text = raw.strip(" \t\r\n.,;:!?\"'()")
    text = re.sub(r"\s+", " ", text)
    text = _LEADING_DETERMINERS.sub("", text).strip()
    return text


def _infer_category(entity_name: str, default_category: str = "General") -> str:
    low = entity_name.lower()
    for keywords, cat in _CATEGORY_HINTS:
        if any(kw in low for kw in keywords):
            return cat
    return default_category


def _split_list_items(raw_obj: str) -> list[str]:
    """Split 'A, B, and C' or 'A and B' into clean entity phrases."""
    # Avoid splitting compound unit/range expressions
    if re.search(r"\b\d+(?:\.\d+)?\s*(?:v|kv|a|kw|nm|bar|psi|rpm|c|kwh|mm)\b", raw_obj.lower()):
        return [_clean_entity_phrase(raw_obj)]
    parts = re.split(r"\s*(?:,\s*(?:and|or)\s*|,\s+|\s+(?:and|or)\s+)\s*", raw_obj)
    cleaned = [_clean_entity_phrase(p) for p in parts]
    return [c for c in cleaned if c and len(c) > 1]


def _infer_intents_for_predicate(predicate: str, evidence: str = "") -> tuple[str, ...]:
    norm = normalize_synapse_name(predicate)
    if norm in _NEW_TYPE_KNOWLEDGE:
        return _NEW_TYPE_KNOWLEDGE[norm]["intents"]
    ev = evidence.lower()
    intents: list[str] = []
    if any(w in norm for w in ("cause", "trigger", "prevent", "induce")):
        intents.append("CAUSE")
    if any(w in norm for w in ("increase", "decrease", "affect", "heat", "cool", "damp")):
        intents.append("EFFECT")
    if any(w in norm for w in ("part", "contain", "consist", "store")):
        intents.append("COMPOSITION")
    if any(w in norm for w in ("locat", "mount", "hous", "found")):
        intents.append("LOCATION")
    if any(w in norm for w in ("measure", "monitor", "volt", "pressur", "unit", "value")):
        intents.append("QUANTITY")
    if any(w in norm for w in ("step", "charg", "lubricat", "filter", "ignit", "regulat", "actuat")):
        intents.append("PROCESS")
    if "function" in ev or norm.endswith(("s", "es")):
        intents.append("FUNCTION")
    if not intents:
        intents.append("RELATIONSHIP")
    return tuple(dict.fromkeys(intents))


class KnowledgeIngestionEngine:
    """10-stage AI-assisted ingestion pipeline supporting text, Markdown, and JSON."""

    def __init__(
        self,
        node_repo: UniversalNodeRepository,
        dynamic_registry: DynamicSynapseRegistry,
        synapse_repos: SynapseRepositoryRegistry,
        synapse_memory: Optional["SynapseMemory"] = None,
        local_ai: Optional["LocalSynapseAI"] = None,
        intent_synapse_map: Optional["IntentSynapseMap"] = None,
        intent_classifier: Optional["IntentClassifier"] = None,
    ) -> None:
        self.node_repo = node_repo
        self.dynamic_registry = dynamic_registry
        self.synapse_repos = synapse_repos
        self.local_ai = local_ai
        self.synapse_memory = (
            synapse_memory
            if synapse_memory is not None
            else (local_ai.synapse_memory if local_ai is not None else None)
        )
        self.intent_synapse_map = intent_synapse_map
        self.intent_classifier = intent_classifier
        if self.synapse_memory is not None:
            self.synapse_memory.sync_from_registry(self.dynamic_registry)

    def ingest_file(
        self,
        path: str | Path,
        fmt: str = "auto",
        source_name: Optional[str] = None,
        default_category: str = "General",
    ) -> IngestionReport:
        file_path = Path(path)
        raw_text = file_path.read_text(encoding="utf-8")
        if fmt == "auto":
            ext = file_path.suffix.lower()
            if ext == ".json":
                fmt = "json"
            elif ext in (".md", ".markdown"):
                fmt = "markdown"
            else:
                fmt = "text"
        return self.ingest(
            raw_text,
            fmt=fmt,
            source_name=source_name or file_path.name,
            default_category=default_category,
        )

    def ingest(
        self,
        raw_content: str | dict[str, Any] | list[Any],
        fmt: str = "auto",
        source_name: str = "direct_input",
        default_category: str = "General",
    ) -> IngestionReport:
        """Execute the full 10-stage knowledge ingestion pipeline."""
        detected_fmt = self._detect_format(raw_content, fmt)
        report = IngestionReport(source=source_name, fmt=detected_fmt)
        report.stage_log.append(f"1.RawInformation: format={detected_fmt}, source={source_name}")

        # Stage 2: Semantic Chunking
        chunks = self._semantic_chunking(raw_content, detected_fmt, source_name)
        report.chunks_processed = len(chunks)
        report.stage_log.append(f"2.SemanticChunking: chunks={len(chunks)}")

        # Stages 3 & 5: Entity & Relationship Extraction (with JSON structured fast-path)
        extracted_entities, triples = self._extract_from_chunks(
            raw_content, chunks, detected_fmt, default_category
        )
        report.entities_extracted = len(extracted_entities)
        report.relationships_extracted = len(triples)
        report.stage_log.append(
            f"3.EntityExtraction: entities={len(extracted_entities)} | "
            f"5.RelationshipExtraction: triples={len(triples)}"
        )

        # Stage 4: Node Resolution (dedup & independent storage; zero embedded edges!)
        node_map: dict[str, int] = {}
        for ent_name, ent_info in extracted_entities.items():
            node, created = self.node_repo.resolve_or_upsert_node(
                name=ent_name,
                core_knowledge=ent_name,
                sub_information=ent_info.get("sub_information", ent_info.get("section", "")),
                category=ent_info.get("category", default_category),
                aliases=ent_info.get("aliases", ()),
                metadata=ent_info.get("metadata"),
                provenance={
                    "source": source_name,
                    "evidence": ent_info.get("evidence", ""),
                    "section": ent_info.get("section", ""),
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            node_map[ent_name] = node.node_id
            if created:
                report.nodes_created += 1
            else:
                report.nodes_reused_dedup += 1

        report.stage_log.append(
            f"4.NodeResolution: created={report.nodes_created}, deduplicated={report.nodes_reused_dedup}"
        )

        # Stages 6-10: Synapse Classification -> Registry Lookup -> Reuse/Propose -> Validation -> Storage
        reused_set: set[str] = set()
        new_set: set[str] = set()
        now_iso = datetime.now(timezone.utc).isoformat()

        for triple in triples:
            # Ensure both endpoint nodes exist cleanly in UniversalNodeRepository
            src_id = node_map.get(triple.subject)
            if src_id is None:
                s_node, s_created = self.node_repo.resolve_or_upsert_node(
                    name=triple.subject,
                    core_knowledge=triple.subject,
                    sub_information=triple.evidence,
                    category=triple.subject_category,
                    provenance={"source": triple.source, "evidence": triple.evidence, "ingested_at": now_iso},
                )
                src_id = s_node.node_id
                node_map[triple.subject] = src_id
                if s_created:
                    report.nodes_created += 1
                else:
                    report.nodes_reused_dedup += 1

            dst_id = node_map.get(triple.obj)
            if dst_id is None:
                d_node, d_created = self.node_repo.resolve_or_upsert_node(
                    name=triple.obj,
                    core_knowledge=triple.obj,
                    sub_information=triple.evidence,
                    category=triple.obj_category,
                    provenance={"source": triple.source, "evidence": triple.evidence, "ingested_at": now_iso},
                )
                dst_id = d_node.node_id
                node_map[triple.obj] = dst_id
                if d_created:
                    report.nodes_created += 1
                else:
                    report.nodes_reused_dedup += 1

            # Stage 6 & 7: Classify & Lookup in DynamicSynapseRegistry / SynapseMemory
            ai_trace: dict[str, Any] = {}
            canonical_type, created_new, rejection = self._classify_and_resolve_synapse(
                triple, ai_trace=ai_trace
            )
            if ai_trace:
                report.ai_consultations.append(ai_trace)
            if rejection is not None:
                report.rejected_proposals.append(rejection)
            if canonical_type is None:
                continue

            if created_new:
                new_set.add(canonical_type)
            else:
                reused_set.add(canonical_type)

            # Stage 10: Store Synapse in its independently indexed repository (never on Node)
            self.synapse_repos.ensure_repository(canonical_type)
            syn = Synapse(
                synapse_id=self.synapse_repos.next_synapse_id(),
                source_id=src_id,
                dest_id=dst_id,
                synapse_type=canonical_type,
                weight=triple.weight,
                metadata={
                    "source": triple.source,
                    "evidence": triple.evidence,
                    "created_at": now_iso,
                    "validation_status": "validated",
                    "priority": 1.4 if created_new else 1.2,
                    **triple.extra_metadata,
                },
            )
            self.synapse_repos.add_synapse(syn, update_index=True)
            report.synapses_stored += 1

        report.reused_synapse_types = sorted(reused_set)
        report.newly_registered_synapse_types = sorted(new_set)
        report.stage_log.append(
            f"6-10.Classification/Registry/Validation/Storage: stored={report.synapses_stored}, "
            f"reused_types={len(reused_set)}, new_types={len(new_set)}"
        )
        return report

    def _detect_format(self, raw_content: str | dict[str, Any] | list[Any], fmt: str) -> str:
        if fmt != "auto":
            return fmt.lower()
        if isinstance(raw_content, (dict, list)):
            return "json"
        stripped = raw_content.strip()
        if stripped.startswith(("{", "[")):
            try:
                json.loads(stripped)
                return "json"
            except json.JSONDecodeError:
                pass
        if re.search(r"^#{1,4}\s+", raw_content, re.MULTILINE) or re.search(
            r"^\s*[-*]\s+", raw_content, re.MULTILINE
        ):
            return "markdown"
        return "text"

    def _semantic_chunking(
        self,
        raw_content: str | dict[str, Any] | list[Any],
        fmt: str,
        source_name: str,
    ) -> list[SemanticChunk]:
        chunks: list[SemanticChunk] = []
        cid = 1

        if fmt == "json":
            payload = (
                json.loads(raw_content) if isinstance(raw_content, str) else raw_content
            )
            if isinstance(payload, dict):
                section = str(payload.get("domain") or payload.get("title") or source_name)
                for fact in payload.get("facts", []):
                    text = fact if isinstance(fact, str) else json.dumps(fact)
                    chunks.append(SemanticChunk(cid, text, section, source_name, "json"))
                    cid += 1
                for doc in payload.get("documents", []):
                    if isinstance(doc, dict):
                        sec = str(doc.get("section") or doc.get("title") or section)
                        txt = str(doc.get("text") or doc.get("content") or "")
                        for sent in self._split_sentences(txt):
                            chunks.append(SemanticChunk(cid, sent, sec, source_name, "json"))
                            cid += 1
                if not chunks and not payload.get("relationships") and not payload.get("entities"):
                    for k, v in payload.items():
                        chunks.append(SemanticChunk(cid, f"{k}: {v}", section, source_name, "json"))
                        cid += 1
            elif isinstance(payload, list):
                for item in payload:
                    if isinstance(item, str):
                        chunks.append(SemanticChunk(cid, item, source_name, source_name, "json"))
                    elif isinstance(item, dict) and "text" in item:
                        chunks.append(
                            SemanticChunk(
                                cid,
                                str(item["text"]),
                                str(item.get("section", source_name)),
                                str(item.get("source", source_name)),
                                "json",
                            )
                        )
                    else:
                        chunks.append(
                            SemanticChunk(cid, json.dumps(item), source_name, source_name, "json")
                        )
                    cid += 1
            return chunks

        # Markdown or Plain Text
        text = str(raw_content)
        current_section = source_name
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            heading_match = re.match(r"^#{1,6}\s+(.+)$", stripped)
            if heading_match:
                current_section = heading_match.group(1).strip()
                continue
            # Strip markdown list markers and bold formatting
            cleaned_line = re.sub(r"^\s*[-*+]\s+", "", stripped)
            cleaned_line = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned_line)
            for sent in self._split_sentences(cleaned_line):
                if len(sent) >= 6:
                    chunks.append(SemanticChunk(cid, sent, current_section, source_name, fmt))
                    cid += 1
        return chunks

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _extract_from_chunks(
        self,
        raw_content: str | dict[str, Any] | list[Any],
        chunks: list[SemanticChunk],
        fmt: str,
        default_category: str,
    ) -> tuple[dict[str, dict[str, Any]], list[ExtractedTriple]]:
        entities: dict[str, dict[str, Any]] = {}
        triples: list[ExtractedTriple] = []

        # Structured JSON entities/relationships fast-path
        if fmt == "json":
            payload = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
            if isinstance(payload, dict):
                src_label = str(payload.get("source") or "json_document")
                section = str(payload.get("domain") or payload.get("title") or src_label)
                for ent in payload.get("entities", []):
                    if isinstance(ent, dict) and ent.get("name"):
                        name = _clean_entity_phrase(str(ent["name"]))
                        entities[name] = {
                            "category": str(ent.get("category") or _infer_category(name, default_category)),
                            "sub_information": str(ent.get("description") or section),
                            "aliases": tuple(ent.get("aliases", ())),
                            "metadata": dict(ent.get("metadata", {})),
                            "evidence": str(ent.get("evidence") or ent.get("description") or name),
                            "section": section,
                        }
                for rel in payload.get("relationships", []):
                    if isinstance(rel, dict) and rel.get("subject") and rel.get("predicate") and rel.get("object"):
                        subj = _clean_entity_phrase(str(rel["subject"]))
                        obj = _clean_entity_phrase(str(rel["object"]))
                        pred = str(rel["predicate"]).strip()
                        ev = str(rel.get("evidence") or f"{subj} {pred} {obj}")
                        src_cat = _infer_category(subj, default_category)
                        dst_cat = _infer_category(obj, default_category)
                        entities.setdefault(subj, {"category": src_cat, "section": section, "evidence": ev})
                        entities.setdefault(obj, {"category": dst_cat, "section": section, "evidence": ev})
                        triples.append(
                            ExtractedTriple(
                                subject=subj,
                                subject_category=src_cat,
                                predicate_phrase=pred,
                                obj=obj,
                                obj_category=dst_cat,
                                evidence=ev,
                                source=str(rel.get("source") or src_label),
                                weight=float(rel.get("weight", 1.2)),
                                extra_metadata=dict(rel.get("metadata", {})),
                            )
                        )

        last_subject: Optional[str] = None
        known_compounds: dict[str, str] = {}
        for chunk in chunks:
            sent = chunk.text.rstrip(".")
            # Resolve simple pronoun coreference to previous subject or section heading
            coref_match = re.match(r"^(?:It|This component|This system|They)\s+(.+)$", sent)
            if coref_match and (last_subject or chunk.section):
                anchor = last_subject or chunk.section
                sent = f"{anchor} {coref_match.group(1)}"

            # Resolve shortened single-word noun coreference (e.g., "mixture" -> "air-fuel mixture")
            # Negative lookahead avoids clobbering compound nouns like "the engine valves"
            for short_tok, full_phrase in known_compounds.items():
                sent = re.sub(
                    rf"\bthe\s+{re.escape(short_tok)}\b(?![\s\-]+[a-zA-Z])",
                    full_phrase,
                    sent,
                    flags=re.IGNORECASE,
                )

            chunk_triples = self._extract_triples_from_sentence(
                sent, chunk.section, chunk.source, default_category
            )
            for tr in chunk_triples:
                last_subject = tr.subject
                for ent_label in (tr.subject, tr.obj):
                    if "-" in ent_label or " " in ent_label:
                        tail = ent_label.split()[-1].lower()
                        if len(tail) > 4:
                            known_compounds.setdefault(tail, ent_label)
                entities.setdefault(
                    tr.subject,
                    {
                        "category": tr.subject_category,
                        "section": chunk.section,
                        "evidence": chunk.text,
                    },
                )
                entities.setdefault(
                    tr.obj,
                    {
                        "category": tr.obj_category,
                        "section": chunk.section,
                        "evidence": chunk.text,
                    },
                )
                triples.append(tr)

        return entities, triples

    def _extract_triples_from_sentence(
        self,
        sentence: str,
        section: str,
        source: str,
        default_category: str,
    ) -> list[ExtractedTriple]:
        results: list[ExtractedTriple] = []

        # Pattern 0a: Process stages ("X operates through ... stages: A, B, C, and D")
        stages_match = re.match(
            r"^(.+?)\s+operates\s+through\s+(?:[a-z0-9\-]+\s+)?stages?\s*:\s*(.+)$",
            sentence,
            re.IGNORECASE,
        )
        if stages_match:
            subj = _clean_entity_phrase(stages_match.group(1))
            stages = [
                f"{s} stage" if not s.lower().endswith(("stage", "stroke")) else s
                for s in _split_list_items(stages_match.group(2))
            ]
            if subj and stages:
                for st in stages:
                    results.append(
                        ExtractedTriple(
                            subject=subj,
                            subject_category=_infer_category(subj, default_category),
                            predicate_phrase="has_step",
                            obj=st,
                            obj_category="Process",
                            evidence=sentence,
                            source=source,
                            weight=1.3,
                            extra_metadata={"section": section, "raw_predicate": "has stage"},
                        )
                    )
                for idx in range(len(stages) - 1):
                    results.append(
                        ExtractedTriple(
                            subject=stages[idx],
                            subject_category="Process",
                            predicate_phrase="precedes",
                            obj=stages[idx + 1],
                            obj_category="Process",
                            evidence=sentence,
                            source=source,
                            weight=1.25,
                            extra_metadata={"section": section, "raw_predicate": "precedes"},
                        )
                    )
                return results

        # Pattern 0b: Relative clause (", which <predicate> ...") -> split onto antecedent noun
        rel_which = re.match(r"^(.+?),\s*which\s+(.+)$", sentence, re.IGNORECASE)
        if rel_which:
            main_part = rel_which.group(1).strip()
            which_rest = rel_which.group(2).strip()
            results.extend(
                self._extract_triples_from_sentence(main_part, section, source, default_category)
            )
            # Antecedent is the final noun phrase after the last preposition
            ant_match = re.search(
                r"(?:.*\b(?:to|from|in|on|at|with|of|into)\s+|^)([A-Za-z0-9\-\s]{2,35})$",
                main_part,
                re.IGNORECASE,
            )
            if ant_match:
                antecedent = _clean_entity_phrase(ant_match.group(1))
                if antecedent:
                    results.extend(
                        self._extract_triples_from_sentence(
                            f"{antecedent} {which_rest}", section, source, default_category
                        )
                    )
            return results

        # Pattern 0c: Strip leading/trailing temporal phrase ("During X, ...", "... during X")
        temporal_stage: Optional[str] = None
        lead_temp = re.match(
            r"^(?:During|Near the end of|At the start of|After|Before)\s+([^,]+),\s*(.+)$",
            sentence,
            re.IGNORECASE,
        )
        if lead_temp:
            temporal_stage = _clean_entity_phrase(lead_temp.group(1))
            sentence_body = lead_temp.group(2).strip()
        else:
            trail_temp = re.match(r"^(.+?)\s+during\s+(?:the\s+)?([^,]+)$", sentence, re.IGNORECASE)
            if trail_temp:
                sentence_body = trail_temp.group(1).strip()
                temporal_stage = _clean_entity_phrase(trail_temp.group(2))
            else:
                sentence_body = sentence

        # Pattern 0d: Handle participial tail clauses (", compressing X", ", forcing X out of Y", ", allowing X to enter Y")
        part_match = re.match(
            r"^(.+?),\s*(allowing|compressing|forcing)\s+(.+)$",
            sentence_body,
            re.IGNORECASE,
        )
        if part_match:
            head_clause = part_match.group(1).strip()
            part_verb = part_match.group(2).lower()
            part_rest = part_match.group(3).strip()
            # Extract subject from head_clause (e.g. "the piston moves upward" -> "piston")
            head_subj_m = re.match(
                r"^(?:.+?\s+(?:while|and)\s+)?(?:the\s+)?([A-Za-z0-9\-\s]{2,35}?)\s+(?:moves|is|opens|closes|rotates)\b",
                head_clause,
                re.IGNORECASE,
            )
            actor = _clean_entity_phrase(head_subj_m.group(1)) if head_subj_m else ""
            # Split compound subclauses in head_clause so intransitive motions don't merge
            for sub_clause in re.split(r"\s+(?:while|and)\s+", head_clause, flags=re.IGNORECASE):
                if re.search(r"\b(?:moves\s+(?:upward|downward)|is\s+(?:open|closed)|opens|closes)\b", sub_clause, re.IGNORECASE):
                    continue
                results.extend(
                    self._extract_triples_from_sentence(sub_clause.strip(), section, source, default_category)
                )

            if part_verb == "allowing":
                allow_m = re.match(r"^(.+?)\s+to\s+enter\s+(.+)$", part_rest, re.IGNORECASE)
                if allow_m:
                    medium = _clean_entity_phrase(allow_m.group(1))
                    dest = _clean_entity_phrase(allow_m.group(2))
                    results.append(
                        ExtractedTriple(
                            subject=medium,
                            subject_category=_infer_category(medium, default_category),
                            predicate_phrase="enters",
                            obj=dest,
                            obj_category=_infer_category(dest, default_category),
                            evidence=sentence,
                            source=source,
                            weight=1.25,
                            extra_metadata={"section": section, "stage": temporal_stage or "", "raw_predicate": "enters"},
                        )
                    )
                    if "intake valve" in head_clause.lower():
                        results.append(
                            ExtractedTriple(
                                subject="intake valve",
                                subject_category="Component",
                                predicate_phrase="enables",
                                obj=medium,
                                obj_category=_infer_category(medium, default_category),
                                evidence=sentence,
                                source=source,
                                weight=1.2,
                                extra_metadata={"section": section, "stage": temporal_stage or "", "raw_predicate": "enables"},
                            )
                        )
            elif part_verb == "compressing" and actor:
                target = _clean_entity_phrase(part_rest)
                results.append(
                    ExtractedTriple(
                        subject=actor,
                        subject_category=_infer_category(actor, default_category),
                        predicate_phrase="compresses",
                        obj=target,
                        obj_category=_infer_category(target, default_category),
                        evidence=sentence,
                        source=source,
                        weight=1.3,
                        extra_metadata={"section": section, "stage": temporal_stage or "", "raw_predicate": "compresses"},
                    )
                )
            elif part_verb == "forcing" and actor:
                force_m = re.match(r"^(.+?)\s+out of\s+(.+)$", part_rest, re.IGNORECASE)
                if force_m:
                    medium = _clean_entity_phrase(force_m.group(1))
                    origin = _clean_entity_phrase(force_m.group(2))
                    results.append(
                        ExtractedTriple(
                            subject=actor,
                            subject_category=_infer_category(actor, default_category),
                            predicate_phrase="expels",
                            obj=medium,
                            obj_category=_infer_category(medium, default_category),
                            evidence=sentence,
                            source=source,
                            weight=1.25,
                            extra_metadata={"section": section, "origin": origin, "stage": temporal_stage or "", "raw_predicate": "forces out"},
                        )
                    )
        def _attach_stage_link(items: list[ExtractedTriple]) -> list[ExtractedTriple]:
            if not temporal_stage or not items:
                return items
            st_norm = temporal_stage.lower()
            for base in ("intake", "compression", "power", "exhaust"):
                if st_norm == base or st_norm == f"{base} stroke":
                    st_name = f"{base} stage"
                    break
            else:
                st_name = temporal_stage
            items.append(
                ExtractedTriple(
                    subject=items[0].subject,
                    subject_category=items[0].subject_category,
                    predicate_phrase="occurs_in",
                    obj=st_name,
                    obj_category="Process",
                    evidence=sentence,
                    source=source,
                    weight=1.15,
                    extra_metadata={"section": section, "raw_predicate": "occurs in"},
                )
            )
            return items

        if part_match and results:
            return _attach_stage_link(results)

        if temporal_stage is not None:
            # Continue extracting from sentence_body cleanly and attach stage link
            sub_res = self._extract_triples_from_sentence(
                sentence_body, section, source, default_category
            )
            return _attach_stage_link(sub_res)

        # Pattern 1: Quantitative operating specification ("X operates at 400 V", "X rated at 150 kW")
        qty_match = re.match(
            r"^(.+?)\s+(?:typically\s+)?(?:operates at|is rated at|rated at|has capacity|produces up to)\s+"
            r"([0-9]+(?:\.[0-9]+)?(?:\s*(?:to|-)\s*[0-9]+(?:\.[0-9]+)?)?)\s*([a-zA-Z%/]+)\b(.*)$",
            sentence,
            re.IGNORECASE,
        )
        if qty_match:
            subj = _clean_entity_phrase(qty_match.group(1))
            val_str = qty_match.group(2).strip()
            unit_str = qty_match.group(3).strip()
            val_label = f"{val_str} {unit_str}"
            if subj and val_str:
                s_cat = _infer_category(subj, default_category)
                results.append(
                    ExtractedTriple(
                        subject=subj,
                        subject_category=s_cat,
                        predicate_phrase="has_value",
                        obj=val_label,
                        obj_category="Quantity",
                        evidence=sentence,
                        source=source,
                        weight=1.3,
                        extra_metadata={"value": val_str, "unit": unit_str, "section": section},
                    )
                )
                results.append(
                    ExtractedTriple(
                        subject=val_label,
                        subject_category="Quantity",
                        predicate_phrase="has_unit",
                        obj=unit_str,
                        obj_category="Quantity",
                        evidence=sentence,
                        source=source,
                        weight=1.1,
                        extra_metadata={"section": section},
                    )
                )
                return results

        # Pattern 2: "X converts/transforms A into B"
        conv_match = re.match(
            r"^(.+?)\s+(?:converts|transforms)\s+(.+?)\s+into\s+(.+)$",
            sentence,
            re.IGNORECASE,
        )
        if conv_match:
            subj = _clean_entity_phrase(conv_match.group(1))
            src_obj = _clean_entity_phrase(conv_match.group(2))
            dst_obj = _clean_entity_phrase(conv_match.group(3))
            if subj and src_obj and dst_obj:
                results.append(
                    ExtractedTriple(
                        subject=src_obj,
                        subject_category=_infer_category(src_obj, default_category),
                        predicate_phrase="transforms_into",
                        obj=dst_obj,
                        obj_category=_infer_category(dst_obj, default_category),
                        evidence=sentence,
                        source=source,
                        weight=1.35,
                        extra_metadata={"agent": subj, "section": section},
                    )
                )
                results.append(
                    ExtractedTriple(
                        subject=subj,
                        subject_category=_infer_category(subj, default_category),
                        predicate_phrase="performs",
                        obj=f"{src_obj} to {dst_obj} conversion",
                        obj_category="Process",
                        evidence=sentence,
                        source=source,
                        weight=1.1,
                        extra_metadata={"section": section},
                    )
                )
                return results

        # Pattern 3: "X transfers/delivers/routes/supplies A [from Y] to B"
        xfer_match = re.match(
            r"^(.+?)\s+(?:transfers|transmits|delivers|routes|supplies)\s+(.+?)\s+to\s+(.+)$",
            sentence,
            re.IGNORECASE,
        )
        if xfer_match:
            subj = _clean_entity_phrase(xfer_match.group(1))
            payload_raw = xfer_match.group(2).strip()
            target = _clean_entity_phrase(xfer_match.group(3))
            from_ent = ""
            from_m = re.match(r"^(.+?)\s+from\s+(.+)$", payload_raw, re.IGNORECASE)
            if from_m:
                payload = _clean_entity_phrase(from_m.group(1))
                from_ent = _clean_entity_phrase(from_m.group(2))
            else:
                payload = _clean_entity_phrase(payload_raw)
            if subj and target:
                for tgt in _split_list_items(target):
                    meta_x: dict[str, Any] = {"transferred_medium": payload, "section": section}
                    if from_ent:
                        meta_x["from_entity"] = from_ent
                    results.append(
                        ExtractedTriple(
                            subject=subj,
                            subject_category=_infer_category(subj, default_category),
                            predicate_phrase="transfers_to",
                            obj=tgt,
                            obj_category=_infer_category(tgt, default_category),
                            evidence=sentence,
                            source=source,
                            weight=1.3,
                            extra_metadata=meta_x,
                        )
                    )
                if from_ent:
                    results.append(
                        ExtractedTriple(
                            subject=from_ent,
                            subject_category=_infer_category(from_ent, default_category),
                            predicate_phrase="transfers_to",
                            obj=subj,
                            obj_category=_infer_category(subj, default_category),
                            evidence=sentence,
                            source=source,
                            weight=1.2,
                            extra_metadata={"transferred_medium": payload, "section": section},
                        )
                    )
                return results

        # Pattern 4: Ordered phrase rules (matched safely on word boundaries)
        for phrase, mapped_pred in _PHRASE_RULES:
            pattern = re.compile(
                rf"^(.+?)\s+(?:typically\s+|directly\s+|actively\s+)?{re.escape(phrase)}\s+(.+)$",
                re.IGNORECASE,
            )
            m = pattern.match(sentence)
            if m:
                subj = _clean_entity_phrase(m.group(1))
                rhs = m.group(2)
                # Strip trailing purpose clause ("... to improve X") if present on main object
                rhs_main = re.split(r"\s+(?:in order to|so as to)\s+", rhs, maxsplit=1)[0]
                objs = _split_list_items(rhs_main)
                if subj and objs:
                    s_cat = _infer_category(subj, default_category)
                    for obj in objs:
                        if obj.lower() == subj.lower():
                            continue
                        results.append(
                            ExtractedTriple(
                                subject=subj,
                                subject_category=s_cat,
                                predicate_phrase=mapped_pred,
                                obj=obj,
                                obj_category=_infer_category(obj, default_category),
                                evidence=sentence,
                                source=source,
                                weight=1.25,
                                extra_metadata={"section": section, "raw_predicate": phrase},
                            )
                        )
                    if results:
                        return results

        # Pattern 5: General SVO fallback for novel domain verbs ("<Subj> <verb> <Obj>")
        svo = re.match(
            r"^(?:The\s+|the\s+)?([A-Za-z][A-Za-z0-9\-\s]{1,50}?)\s+(push|pushes|[a-z]{3,20}s)\s+([a-zA-Z0-9\-\s,]{2,80}?)(?:\s+(?:downward|upward|inward|outward))?$",
            sentence,
        )
        if svo:
            subj = _clean_entity_phrase(svo.group(1))
            verb = normalize_synapse_name(svo.group(2))
            objs = _split_list_items(svo.group(3))
            if subj and verb and objs and verb not in ("gases", "valves", "stages"):
                for obj in objs:
                    results.append(
                        ExtractedTriple(
                            subject=subj,
                            subject_category=_infer_category(subj, default_category),
                            predicate_phrase=verb,
                            obj=obj,
                            obj_category=_infer_category(obj, default_category),
                            evidence=sentence,
                            source=source,
                            weight=1.1,
                            extra_metadata={"section": section, "extracted_via": "svo_fallback"},
                        )
                    )
        return results

    def _classify_and_resolve_synapse(
        self,
        triple: ExtractedTriple,
        ai_trace: Optional[dict[str, Any]] = None,
    ) -> tuple[Optional[str], bool, Optional[dict[str, str]]]:
        """Classify predicate phrase, consult SynapseMemory/LocalAI, reuse or propose & validate."""
        if self.local_ai is not None:
            surface_pred = str(
                triple.extra_metadata.get("raw_predicate") or triple.predicate_phrase
            )
            decision = self.local_ai.resolve_relationship(
                subject=triple.subject,
                predicate_phrase=surface_pred,
                obj=triple.obj,
                evidence=triple.evidence,
            )
            if ai_trace is not None:
                ai_trace.update({
                    "predicate_phrase": surface_pred,
                    "action": decision.action,
                    "synapse_name": decision.synapse_name,
                    "memory_query": decision.memory_query,
                    "memory_matches": decision.memory_matches,
                    "step1_input_tokens": decision.step1_input_tokens,
                    "step2_input_tokens": decision.step2_input_tokens,
                    "memory_guided_input_tokens": decision.memory_guided_input_tokens,
                    "full_vocabulary_input_tokens": decision.full_vocabulary_input_tokens,
                    "inference_ms": decision.inference_ms,
                })

            if decision.action == "reuse":
                resolved = self.dynamic_registry.resolve_name(decision.synapse_name)
                if resolved is not None:
                    return resolved, False, None

            # Proposal path (also checks DynamicSynapseRegistry semantic overlap guard)
            norm_pred = normalize_synapse_name(decision.synapse_name)
            definition = decision.semantic_definition
            intents = decision.applicable_intents
        else:
            norm_pred = normalize_synapse_name(triple.predicate_phrase)
            definition = ""
            intents = ()

        if not norm_pred:
            return None, False, {"phrase": triple.predicate_phrase, "reason": "empty_predicate"}

        # Stage 7: Registry & SynapseMemory lookup (exact canonical or alias)
        existing = self.dynamic_registry.resolve_name(norm_pred)
        if existing is not None:
            if self.synapse_memory is not None and not self.synapse_memory.exists(existing):
                self.synapse_memory.add_registered(existing, self.dynamic_registry)
            return existing, False, None

        # Stage 8: Generate semantic proposal & check semantic overlap against existing types
        known_meta = _NEW_TYPE_KNOWLEDGE.get(norm_pred)
        if known_meta is not None:
            definition = definition or known_meta["definition"]
            intents = intents or known_meta["intents"]
            aliases = tuple(known_meta.get("aliases", ()))
            src_constraints = tuple(known_meta.get("source_constraints", (triple.subject_category,)))
            dst_constraints = tuple(known_meta.get("dest_constraints", (triple.obj_category,)))
            inverse = known_meta.get("inverse")
        else:
            if not definition:
                definition = (
                    f"Domain relationship '{norm_pred}' expressing how {triple.subject_category} "
                    f"relates to {triple.obj_category} (e.g., '{triple.evidence}')."
                )
            if not intents:
                intents = _infer_intents_for_predicate(norm_pred, triple.evidence)
            aliases = ()
            src_constraints = (triple.subject_category,)
            dst_constraints = (triple.obj_category,)
            inverse = None

        matched, score, reason = self.dynamic_registry.check_semantic_overlap(
            norm_pred, semantic_definition=definition, aliases=aliases
        )
        if matched is not None:
            # Reuse semantically equivalent existing type!
            return matched, False, None

        # Stage 9: Evaluate applicable intents & validate proposal
        validation_status = "validated"
        classifier = self.intent_classifier
        if classifier is None and self.local_ai is not None and self.intent_synapse_map is not None:
            from .intent_classifier import IntentClassifier
            classifier = IntentClassifier(self.local_ai)
            self.intent_classifier = classifier

        if classifier is not None:
            cls_res = classifier.classify_synapse_intents(norm_pred, definition)
            if cls_res.validation_status == "pending_validation":
                validation_status = "pending_validation"
                intents = ()
            elif cls_res.applicable_intents:
                intents = cls_res.applicable_intents

        is_valid, msg, reuse = self.dynamic_registry.validate_proposal(
            norm_pred,
            semantic_definition=definition,
            applicable_intents=intents,
            aliases=aliases,
            require_intents=(validation_status != "pending_validation"),
        )
        if not is_valid:
            if reuse is not None:
                return reuse, False, None
            return None, False, {"phrase": norm_pred, "reason": msg}

        spec, created_new = self.dynamic_registry.register_type(
            canonical_name=norm_pred,
            semantic_definition=definition,
            applicable_intents=intents,
            aliases=aliases,
            source_constraints=src_constraints,
            dest_constraints=dst_constraints,
            inverse_relationship=inverse,
            source_and_evidence={
                "source": triple.source,
                "evidence": triple.evidence,
                "proposed_by": (
                    "LocalSynapseAI+KnowledgeIngestionEngine"
                    if self.local_ai is not None
                    else "KnowledgeIngestionEngine"
                ),
            },
            validation_status=validation_status,
        )
        self.synapse_repos.ensure_repository(spec.canonical_name)
        if self.synapse_memory is not None:
            self.synapse_memory.add_registered(spec.canonical_name, self.dynamic_registry)
        if self.intent_synapse_map is not None and spec.validation_status == "validated" and spec.applicable_intents:
            self.intent_synapse_map.associate_synapse(spec.type_id, spec.applicable_intents, persist=True)
        return spec.canonical_name, created_new, None
