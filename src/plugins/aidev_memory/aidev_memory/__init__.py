"""AIDev 单桶记忆算法 SDK 的公共工具、模型和同步回调协议。"""

from .catalog_models import (
    CatalogDomain,
    CatalogPlanStepResult,
    CatalogSnapshot,
    CatalogSnapshotResult,
    CatalogTopic,
    CatalogWorkDomain,
    CatalogWorkTopic,
    CatalogWorkTree,
    TopicSpec,
    TopicSplitDecision,
)
from .clustering import (
    assign_split_topic_members,
    cluster_cross_domain_experiences,
    cluster_in_domain_sources,
    cluster_memories_for_catalog,
    cluster_topic_memories_for_merge,
)
from .config import AlgorithmConfig
from .models import (
    BehaviorDraft,
    CatalogPlanBatches,
    DeriveMode,
    DreamSourceGroup,
    Layer,
    MemoryBody,
    MemoryCandidate,
    MemoryItem,
    MemoryType,
    MergedDerivedDraft,
    MergedSourceDraft,
    ResolveDecision,
    ReviewPlan,
    SourceType,
    TopicSplitAssignment,
)
from .runtime import LLMAttempt, LLMError, LLMInvoker, LLMRequest, RuntimeHooks
from .tools.catalog import (
    ToolHandleMap,
    finalize_catalog_snapshot,
    plan_catalog_assignments,
    propose_topic_split,
    render_catalog_summary,
)
from .tools.dream import derive_memories, extract_behavior_pattern, review_derived_memory
from .tools.merge import merge_derived_memories, merge_source_memories
from .tools.session import SessionExtractResult, SessionMessage, SessionToolCall, extract_session_memories
from .tools.write import resolve_memory, write_memory

__version__ = "0.0.1rc2"

__all__ = [
    "__version__",
    "AlgorithmConfig",
    "LLMAttempt",
    "LLMError",
    "LLMInvoker",
    "LLMRequest",
    "RuntimeHooks",
    "BehaviorDraft",
    "CatalogDomain",
    "CatalogPlanBatches",
    "CatalogPlanStepResult",
    "CatalogSnapshot",
    "CatalogSnapshotResult",
    "CatalogTopic",
    "CatalogWorkDomain",
    "CatalogWorkTopic",
    "CatalogWorkTree",
    "DeriveMode",
    "DreamSourceGroup",
    "Layer",
    "MemoryBody",
    "MemoryCandidate",
    "MemoryItem",
    "MemoryType",
    "MergedDerivedDraft",
    "MergedSourceDraft",
    "ResolveDecision",
    "ReviewPlan",
    "SessionExtractResult",
    "SessionMessage",
    "SessionToolCall",
    "SourceType",
    "ToolHandleMap",
    "TopicSpec",
    "TopicSplitAssignment",
    "TopicSplitDecision",
    "assign_split_topic_members",
    "cluster_cross_domain_experiences",
    "cluster_in_domain_sources",
    "cluster_memories_for_catalog",
    "cluster_topic_memories_for_merge",
    "derive_memories",
    "extract_behavior_pattern",
    "extract_session_memories",
    "finalize_catalog_snapshot",
    "merge_derived_memories",
    "merge_source_memories",
    "plan_catalog_assignments",
    "propose_topic_split",
    "render_catalog_summary",
    "resolve_memory",
    "review_derived_memory",
    "write_memory",
]
