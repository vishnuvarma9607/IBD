"""IBD: Intent-Based Dynamic Graph Architecture & Knowledge System."""

from .schema import (
    FOUNDATIONAL_INTENTS,
    INTENT_MAPPING,
    SYNAPSE_TYPES,
    Node,
    Synapse,
    SynapseTypeSpec,
    validate_intent_mappings,
)
from .dynamic_registry import DynamicSynapseRegistry, normalize_synapse_name
from .repositories import (
    SynapseRepository,
    SynapseRepositoryRegistry,
    UniversalNodeRepository,
)
from .engines import (
    EngineA,
    EngineB,
    EngineC,
    EngineAResult,
    EngineBResult,
    EngineCResult,
    VirtualGraphView,
)
from .ingestion import IngestionReport, KnowledgeIngestionEngine
from .automotive_seed import load_automotive_knowledge_base
from .query import (
    IBDQueryEngine,
    IntentDetectionResult,
    QueryResponse,
    create_automotive_ibd_system,
    load_ibd_state,
    save_ibd_state,
)
from .synapse_memory import SynapseMemory
from .local_ai import (
    AIDecision,
    DEFAULT_MODEL_ID,
    LocalSynapseAI,
    SYNAPSE_MEMORY_SYSTEM_INSTRUCTION,
)
from .intent_synapse_map import (
    ActiveSynapseSet,
    IntentSynapseMap,
    MappingValidationReport,
)
from .intent_classifier import (
    IntentClassificationResult,
    IntentClassifier,
    SynapseIntentClassificationResult,
)

__all__ = [
    "FOUNDATIONAL_INTENTS",
    "INTENT_MAPPING",
    "SYNAPSE_TYPES",
    "Node",
    "Synapse",
    "SynapseTypeSpec",
    "validate_intent_mappings",
    "DynamicSynapseRegistry",
    "normalize_synapse_name",
    "SynapseRepository",
    "SynapseRepositoryRegistry",
    "UniversalNodeRepository",
    "EngineA",
    "EngineB",
    "EngineC",
    "EngineAResult",
    "EngineBResult",
    "EngineCResult",
    "VirtualGraphView",
    "IngestionReport",
    "KnowledgeIngestionEngine",
    "load_automotive_knowledge_base",
    "IBDQueryEngine",
    "IntentDetectionResult",
    "QueryResponse",
    "create_automotive_ibd_system",
    "load_ibd_state",
    "save_ibd_state",
    "SynapseMemory",
    "AIDecision",
    "DEFAULT_MODEL_ID",
    "LocalSynapseAI",
    "SYNAPSE_MEMORY_SYSTEM_INSTRUCTION",
    "ActiveSynapseSet",
    "IntentSynapseMap",
    "MappingValidationReport",
    "IntentClassificationResult",
    "IntentClassifier",
    "SynapseIntentClassificationResult",
]
