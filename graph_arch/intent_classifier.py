"""IntentClassifier: semantic intent classification using the local Qwen2.5-3B MLX model."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any

from .local_ai import LocalSynapseAI, _extract_json_obj
from .schema import FOUNDATIONAL_INTENTS

FOUNDATIONAL_INTENT_DEFINITIONS: dict[str, str] = {
    "DEFINITION": "what an entity is, formal meaning, category membership",
    "IDENTIFICATION": "distinguishing features, diagnostic symptoms, identity",
    "DESCRIPTION": "physical attributes, characteristics, qualitative properties",
    "CLASSIFICATION": "taxonomy, subclass, type or category hierarchy",
    "COMPOSITION": "constituent parts, subcomponents, consists of, contains",
    "FUNCTION": "operational role, capability, what a component does/performs/produces",
    "PURPOSE": "intended design objective, why a component exists",
    "CAUSE": "root causes, triggers, failure modes, causal origins",
    "EFFECT": "consequences, impacts, increases or decreases",
    "PROCESS": "sequential stages, energy/state transformations, how a mechanism operates",
    "COMPARISON": "similarities, differences, greater/less comparisons between entities",
    "RELATIONSHIP": "couplings, connections, interactions, dependencies, force/signal transfer",
    "LOCATION": "physical mounting position, where something is located or occurs",
    "PROCEDURE": "how to prevent, fix, service, maintain, steps, tools, materials, constraints",
    "QUANTITY": "numeric values, ratings, units, measurements",
}

_INTENT_DEF_BLOCK = "\n".join(
    f"- {k}: {v}" for k, v in FOUNDATIONAL_INTENT_DEFINITIONS.items()
)


@dataclass(slots=True)
class IntentClassificationResult:
    query: str
    primary_intent: str
    secondary_intents: list[str]
    all_intents: list[str]
    entities: list[str]
    confidence: float
    fallback_used: bool
    classification_ms: float
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_intent": self.primary_intent,
            "secondary_intents": list(self.secondary_intents),
            "entities": list(self.entities),
            "confidence": self.confidence,
            "fallback_used": self.fallback_used,
            "classification_ms": self.classification_ms,
        }


@dataclass(slots=True)
class SynapseIntentClassificationResult:
    canonical_name: str
    applicable_intents: tuple[str, ...]
    confidence: float
    validation_status: str  # "validated" | "pending_validation"
    classification_ms: float
    raw_output: str = ""


class IntentClassifier:
    """Semantic query & synapse-definition classifier backed by LocalSynapseAI."""

    def __init__(
        self,
        local_ai: LocalSynapseAI,
        confidence_threshold: float = 0.55,
    ) -> None:
        self.local_ai = local_ai
        self.confidence_threshold = confidence_threshold

    def classify_query(self, query: str) -> IntentClassificationResult:
        """Classify a natural-language query against the 15 foundational intent definitions."""
        t0 = time.perf_counter()
        sys_prompt = (
            "Classify the query semantically against the 15 intents below. "
            "Include ALL applicable secondary_intents when a query has multiple parts "
            "(e.g., how it operates + components involved, or causes + prevention). "
            "Extract specific domain entities (nouns/subsystems). "
            "If the query is vague, generic, or has no clear technical entity/intent, "
            "give confidence <= 0.45.\n"
            f"Intents:\n{_INTENT_DEF_BLOCK}\n"
            "Examples:\n"
            'Q: "What is the purpose of a thermostat?" -> '
            '{"primary_intent":"PURPOSE","secondary_intents":[],"entities":["thermostat"],"confidence":0.92}\n'
            'Q: "How does a hydraulic pump pressurize fluid and connect to the caliper?" -> '
            '{"primary_intent":"PROCESS","secondary_intents":["RELATIONSHIP","FUNCTION"],"entities":["hydraulic pump","caliper"],"confidence":0.90}\n'
            'Q: "What causes brake fade and how can it be prevented?" -> '
            '{"primary_intent":"CAUSE","secondary_intents":["PROCEDURE"],"entities":["brake fade"],"confidence":0.89}\n'
            'Q: "Tell me something about stuff." -> '
            '{"primary_intent":"DESCRIPTION","secondary_intents":[],"entities":[],"confidence":0.30}\n'
            "Output ONLY one JSON object."
        )
        raw_out = self.local_ai.generate(sys_prompt, f"Q: {query}", max_tokens=120)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        parsed = _extract_json_obj(raw_out)
        valid_set = set(FOUNDATIONAL_INTENTS)

        raw_primary = str(parsed.get("primary_intent", "")).strip().upper()
        primary = raw_primary if raw_primary in valid_set else ""

        sec_list: list[str] = []
        for item in parsed.get("secondary_intents", []) or []:
            cand = str(item).strip().upper()
            if cand in valid_set and cand != primary and cand not in sec_list:
                sec_list.append(cand)

        entities = [
            str(e).strip()
            for e in (parsed.get("entities", []) or [])
            if str(e).strip()
        ]

        try:
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, round(confidence, 4)))

        fallback_used = (not primary) or (confidence < self.confidence_threshold)
        if not primary:
            primary = "RELATIONSHIP"

        all_intents = [primary, *sec_list]
        return IntentClassificationResult(
            query=query,
            primary_intent=primary,
            secondary_intents=sec_list,
            all_intents=all_intents,
            entities=entities,
            confidence=confidence,
            fallback_used=fallback_used,
            classification_ms=elapsed_ms,
            raw_output=raw_out,
        )

    def classify_synapse_intents(
        self,
        canonical_name: str,
        semantic_definition: str,
    ) -> SynapseIntentClassificationResult:
        """Evaluate a newly registered synapse's semantic definition against the 15 intents."""
        t0 = time.perf_counter()
        sys_prompt = (
            "Evaluate the relationship type's semantic definition against the 15 foundational intents below. "
            "Select 1 to 3 intents where this relationship is clearly applicable. "
            "ONLY if the definition is genuinely vague or meaningless (like 'unknown things' or 'unspecified'), "
            "output empty applicable_intents [] and confidence <= 0.45.\n"
            f"Intents:\n{_INTENT_DEF_BLOCK}\n"
            "Examples:\n"
            'Relationship: lubricates | Semantic definition: Delivers oil film between moving parts to reduce friction. -> '
            '{"applicable_intents":["FUNCTION","PURPOSE","PROCESS"],"confidence":0.91}\n'
            'Relationship: vague_relation | Semantic definition: Unclear generic association between unspecified items. -> '
            '{"applicable_intents":[],"confidence":0.35}\n'
            'Output ONLY JSON: {"applicable_intents":["INTENT1"],"confidence":0.0}'
        )
        usr_prompt = (
            f"Relationship: {canonical_name}\n"
            f"Semantic definition: {semantic_definition}"
        )
        raw_out = self.local_ai.generate(sys_prompt, usr_prompt, max_tokens=96)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        parsed = _extract_json_obj(raw_out)
        valid_set = set(FOUNDATIONAL_INTENTS)
        intents = tuple(
            dict.fromkeys(
                str(i).strip().upper()
                for i in (parsed.get("applicable_intents", []) or [])
                if str(i).strip().upper() in valid_set
            )
        )
        try:
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, round(confidence, 4)))

        if confidence < self.confidence_threshold or (len(intents) == 0 and confidence < 0.70):
            status = "pending_validation"
        else:
            status = "validated"

        return SynapseIntentClassificationResult(
            canonical_name=canonical_name,
            applicable_intents=intents,
            confidence=confidence,
            validation_status=status,
            classification_ms=elapsed_ms,
            raw_output=raw_out,
        )
