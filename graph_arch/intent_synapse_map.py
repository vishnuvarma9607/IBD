"""IntentSynapseMap: persistent intent-to-synapse ID set mappings and set union."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from .dynamic_registry import DynamicSynapseRegistry
from .schema import FOUNDATIONAL_INTENTS, INTENT_MAPPING


@dataclass(slots=True)
class ActiveSynapseSet:
    """Result of S_ACTIVE = S(I1) U S(I2) U ... U S(Ik)."""

    intents: tuple[str, ...]
    synapse_ids: frozenset[str]
    ordered_ids: tuple[str, ...]
    synapse_names: tuple[str, ...]
    per_intent_ids: dict[str, frozenset[str]]
    total_before_union: int
    unique_after_union: int
    duplicates_eliminated: int


@dataclass
class MappingValidationReport:
    total_entries_checked: int = 0
    exact_matches: list[dict[str, str]] = field(default_factory=list)
    reused_equivalents: list[dict[str, str]] = field(default_factory=list)
    unresolved_entries: list[dict[str, str]] = field(default_factory=list)
    invalid_persisted_ids_removed: list[dict[str, str]] = field(default_factory=list)
    synced_dynamic_associations: int = 0


class IntentSynapseMap:
    """Persistent mapping from the 15 foundational intents to sets of stable Synapse IDs."""

    def __init__(
        self,
        registry: DynamicSynapseRegistry,
        storage_path: Optional[str | Path] = None,
    ) -> None:
        self.registry = registry
        self.storage_path: Optional[Path] = Path(storage_path) if storage_path is not None else None
        self._map: dict[str, set[str]] = {intent: set() for intent in FOUNDATIONAL_INTENTS}
        self._resolution_log: list[dict[str, str]] = []
        self._unresolved: list[dict[str, str]] = []
        self.last_validation_report = MappingValidationReport()

        if self.storage_path is not None and self.storage_path.exists():
            self.load()
        self.reconcile_with_registry()

    def reconcile_with_registry(self) -> MappingValidationReport:
        """Validate and reconcile all intent sets against DynamicSynapseRegistry."""
        report = MappingValidationReport()

        # 1. Remove any invalid/unregistered IDs loaded from stale disk state
        for intent, id_set in list(self._map.items()):
            for sid in list(id_set):
                spec = self.registry.get_by_id(sid)
                if spec is None:
                    id_set.remove(sid)
                    report.invalid_persisted_ids_removed.append(
                        {"intent": intent, "synapse_id": sid, "reason": "unregistered_id"}
                    )

        # 2. Validate & resolve all 15 initial INTENT_MAPPING entries (no silent skipping)
        res_log: list[dict[str, str]] = []
        unresolved: list[dict[str, str]] = []
        for intent, entry_names in INTENT_MAPPING.items():
            bucket = self._map.setdefault(intent, set())
            for entry in entry_names:
                report.total_entries_checked += 1
                # Direct canonical lookup
                direct_spec = self.registry.get(entry)
                if direct_spec is not None:
                    bucket.add(direct_spec.type_id)
                    if direct_spec.canonical_name == entry:
                        detail = {
                            "intent": intent,
                            "entry": entry,
                            "resolved_id": direct_spec.type_id,
                            "resolved_name": direct_spec.canonical_name,
                            "status": "exact_canonical",
                        }
                        report.exact_matches.append(detail)
                    else:
                        detail = {
                            "intent": intent,
                            "entry": entry,
                            "resolved_id": direct_spec.type_id,
                            "resolved_name": direct_spec.canonical_name,
                            "status": "reused_alias_equivalent",
                            "explanation": (
                                f"'{entry}' is not one of the 67 canonical type names; "
                                f"resolved via registered alias to canonical '{direct_spec.canonical_name}' ({direct_spec.type_id})."
                            ),
                        }
                        report.reused_equivalents.append(detail)
                    res_log.append(detail)
                    continue

                # Semantic overlap fallback check
                matched_name, sim_score, reason = self.registry.check_semantic_overlap(entry)
                if matched_name is not None:
                    matched_spec = self.registry.get(matched_name)
                    if matched_spec is not None:
                        bucket.add(matched_spec.type_id)
                        detail = {
                            "intent": intent,
                            "entry": entry,
                            "resolved_id": matched_spec.type_id,
                            "resolved_name": matched_spec.canonical_name,
                            "status": "reused_semantic_equivalent",
                            "explanation": f"Matched '{matched_name}' ({reason}, score={sim_score}).",
                        }
                        report.reused_equivalents.append(detail)
                        res_log.append(detail)
                        continue

                # Never silently skip unresolved entries
                miss = {
                    "intent": intent,
                    "entry": entry,
                    "status": "unresolved",
                    "explanation": f"No canonical or semantically equivalent synapse type found for '{entry}'.",
                }
                report.unresolved_entries.append(miss)
                unresolved.append(miss)

        # 3. Sync all validated dynamic/registered types from DynamicSynapseRegistry
        for spec in self.registry.list_types(include_unvalidated=False):
            for intent in spec.applicable_intents:
                key = intent.strip().upper()
                bucket = self._map.setdefault(key, set())
                if spec.type_id not in bucket:
                    bucket.add(spec.type_id)
                    report.synced_dynamic_associations += 1

        self._resolution_log = res_log
        self._unresolved = unresolved
        self.last_validation_report = report
        self.save()
        return report

    def associate_synapse(
        self,
        synapse_name_or_id: str,
        intents: Sequence[str],
        persist: bool = True,
    ) -> list[str]:
        """Insert a registered Synapse ID into the specified intent sets."""
        spec = self.registry.get_by_id(synapse_name_or_id) or self.registry.get(synapse_name_or_id)
        if spec is None:
            raise KeyError(f"Cannot associate unregistered synapse '{synapse_name_or_id}' in IntentSynapseMap.")
        if spec.validation_status != "validated":
            return []

        added_intents: list[str] = []
        for intent in intents:
            key = intent.strip().upper()
            if not key:
                continue
            bucket = self._map.setdefault(key, set())
            if spec.type_id not in bucket:
                bucket.add(spec.type_id)
                added_intents.append(key)
            # Keep DynamicSynapseRegistry intent index synchronized as well
            self.registry.add_intent_association(spec.canonical_name, key)

        if persist and added_intents:
            self.save()
        return added_intents

    def get_synapse_ids(self, intent: str) -> frozenset[str]:
        return frozenset(self._map.get(intent.strip().upper(), set()))

    def get_synapse_names(self, intent: str) -> tuple[str, ...]:
        ids = sorted(self.get_synapse_ids(intent))
        names: list[str] = []
        for sid in ids:
            spec = self.registry.get_by_id(sid)
            if spec is not None:
                names.append(spec.canonical_name)
        return tuple(names)

    def union_for_intents(self, intents: Sequence[str]) -> ActiveSynapseSet:
        """Compute proper set union S_ACTIVE = S(I1) U S(I2) U ... U S(Ik)."""
        norm_intents = tuple(dict.fromkeys(i.strip().upper() for i in intents if i and i.strip()))
        per_intent: dict[str, frozenset[str]] = {}
        active_ids: set[str] = set()
        total_before = 0

        for intent in norm_intents:
            s_i = self._map.get(intent, set())
            per_intent[intent] = frozenset(s_i)
            total_before += len(s_i)
            active_ids |= s_i

        ordered_ids = tuple(sorted(active_ids))
        names: list[str] = []
        for sid in ordered_ids:
            spec = self.registry.get_by_id(sid)
            if spec is not None:
                names.append(spec.canonical_name)

        return ActiveSynapseSet(
            intents=norm_intents,
            synapse_ids=frozenset(active_ids),
            ordered_ids=ordered_ids,
            synapse_names=tuple(names),
            per_intent_ids=per_intent,
            total_before_union=total_before,
            unique_after_union=len(active_ids),
            duplicates_eliminated=max(0, total_before - len(active_ids)),
        )

    def all_mappings_by_id(self) -> dict[str, list[str]]:
        return {intent: sorted(ids) for intent, ids in self._map.items()}

    def all_mappings_detailed(self) -> dict[str, list[dict[str, str]]]:
        out: dict[str, list[dict[str, str]]] = {}
        for intent, ids in self._map.items():
            items: list[dict[str, str]] = []
            for sid in sorted(ids):
                spec = self.registry.get_by_id(sid)
                if spec is not None:
                    items.append({"type_id": sid, "canonical_name": spec.canonical_name})
            out[intent] = items
        return out

    @property
    def resolution_log(self) -> list[dict[str, str]]:
        return list(self._resolution_log)

    @property
    def unresolved_entries(self) -> list[dict[str, str]]:
        return list(self._unresolved)

    def save(self) -> None:
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "registry_version": self.registry.version,
            "intent_synapse_sets": self.all_mappings_by_id(),
            "mapping_resolutions": [
                r for r in self._resolution_log if r.get("status") != "exact_canonical"
            ],
            "unresolved_entries": self._unresolved,
        }
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        if self.storage_path is None or not self.storage_path.exists():
            return
        data = json.loads(self.storage_path.read_text(encoding="utf-8"))
        raw_sets = data.get("intent_synapse_sets", {})
        self._map = {intent: set() for intent in FOUNDATIONAL_INTENTS}
        for intent, ids in raw_sets.items():
            key = intent.strip().upper()
            self._map[key] = set(str(sid) for sid in ids)
