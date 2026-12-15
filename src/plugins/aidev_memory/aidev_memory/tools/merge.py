"""合并源记忆和派生记忆，仅返回待提交的草稿。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from typing import Any

from .dream import _has_cross_evidence, _source_map, _source_payload
from .session import DETAIL_SEPARATOR, _details, _redact
from ..config import AlgorithmConfig
from ..models import (
    TYPES,
    DeriveMode,
    MemoryBody,
    MemoryCandidate,
    MemoryItem,
    MemoryType,
    MergedDerivedDraft,
    MergedSourceDraft,
    _body,
)
from ..prompt_loader import (
    PromptValidationError,
    _ids,
    _is_empty_optional,
    _object,
    _string,
    build_short_handles,
    invoke,
    validate_evidence,
)
from ..runtime import LLMInvoker, RuntimeHooks

_MergeItem = tuple[str, MemoryItem | MemoryCandidate]


def _merge_inputs(items: Sequence[_MergeItem]) -> dict[str, MemoryItem]:
    """统一投影平台记录与新候选，校验版本标识和合并必需字段。"""
    inputs = {}
    for mid, raw in items:
        if isinstance(raw, MemoryCandidate):
            if mid != "candidate":
                raise ValueError("新候选的记忆 ID 必须为 candidate")
            item = MemoryItem(memory_id=mid, layer=raw.layer, type=raw.type, body=raw.body, from_refs=raw.from_refs)
        else:
            item = MemoryItem.model_validate(raw)
        if mid in inputs or mid != item.memory_id:
            raise ValueError("合并记忆的 ID 必须互不重复且与条目一致")
        if item.layer is None or item.type is None or item.body is None:
            raise ValueError("合并记忆必须提供层级、类型与正文")
        if item.created_at is None and mid != "candidate":
            raise ValueError("已落库的合并记忆必须提供创建时间")
        inputs[mid] = item
    if len(inputs) < 2:
        raise ValueError("合并至少需要两条记忆")
    return inputs


def _retention_metrics(
    item: MemoryItem, created_at: datetime, now: datetime, config: AlgorithmConfig
) -> tuple[int, float]:
    """计算随闲置时间衰减的引用强度与新鲜度加权分。"""
    count = item.access_count
    idle_days = max(0.0, (now - (item.last_accessed_at or created_at)).total_seconds() / 86400)
    age_days = max(0.0, (now - created_at).total_seconds() / 86400)
    strength = math.log1p(count) * math.exp(-idle_days / config.idle_decay_days)
    recency = math.exp(-age_days / config.recency_decay_days)
    weights = config.tie_break_weights
    score = weights["strength"] * strength / (1 + strength) + weights["recency"] * recency
    return count, round(score, 2)


def _render_items(
    inputs: dict[str, MemoryItem],
    now: datetime | None,
    config: AlgorithmConfig,
    *,
    derived: bool,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """按时间稳定排序，未落库候选排在末尾；返回提示词输入和有序的句柄映射。"""
    instant = now.astimezone(UTC) if now is not None else datetime.now(UTC)
    ordered = sorted(inputs.values(), key=lambda item: (item.created_at is None, item.created_at or instant))
    reference = instant if now is not None else max(instant, *(item.created_at or instant for item in ordered))
    ids = [item.memory_id for item in ordered if item.memory_id != "candidate"]
    handles, _ = build_short_handles(ids, "d" if derived else "m")
    rendered = []
    reverse = {}
    for item in ordered:
        created_at = item.created_at or instant
        handle = handles.get(item.memory_id, "candidate")
        reverse[handle] = item.memory_id
        row = {
            "memory_id": handle,
            "layer": item.layer,
            "type": item.type,
            "created_at": created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            **item.body.model_dump(exclude_none=True),
        }
        if not derived:
            row["access_count"], row["score"] = _retention_metrics(item, created_at, reference, config)
        rendered.append(row)
    return rendered, reverse


def _validate_source_merge(
    value: Any,
    *,
    targeted: bool,
    types: tuple[MemoryType, ...],
    handles: set[str],
    config: AlgorithmConfig,
) -> list[dict[str, Any]]:
    """校验每条草稿的类型、明细和互斥引用，定向合并必须覆盖全部输入。"""
    rows = _object(value, ("memories",))["memories"]
    if not isinstance(rows, list):
        raise PromptValidationError("合并结果 memories 必须为数组")
    if targeted and len(rows) != 1:
        raise PromptValidationError("定向合并必须返回一条记忆")
    used: set[str] = set()
    results = []
    for row in rows:
        _object(row, ("type", "content", "from_refs"), ("details", "conditions"))
        refs = set(_ids(row["from_refs"], deduplicate=True))
        if len(refs) < 2 or not refs <= handles:
            raise PromptValidationError("每条草稿须引用至少两条不同的输入记忆，且不得引用其他记忆")
        if targeted and refs != handles:
            raise PromptValidationError("定向合并必须引用全部输入记忆")
        if used.intersection(refs):
            raise PromptValidationError("同一条输入记忆不能分配给多条合并草稿")
        used.update(refs)
        body = _body({k: v for k, v in row.items() if k not in ("details", "from_refs")}, types, config)
        if not _is_empty_optional(row.get("details")):
            if body["type"] != "fact":
                raise PromptValidationError("仅事实记忆允许提供明细")
            body["details"] = _string(row["details"])
        results.append({**body, "from_refs": refs})
    return results


def _fact_details(draft: dict[str, Any], inputs: list[MemoryBody], config: AlgorithmConfig) -> str | None:
    """优先脱敏并裁剪模型给出的明细，缺省时按时间拼接已引用的原始明细并去重。"""
    if "details" in draft:
        marker = config.text("[已脱敏]", "[redacted]")
        return _details([_redact(draft["details"], None, marker)], config, deduplicate=False)
    parts = [part for body in inputs if body.details for part in body.details.split(DETAIL_SEPARATOR)]
    return _details(parts, config, deduplicate=True)


def merge_source_memories(
    items: Sequence[_MergeItem],
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
    target_type: MemoryType | None = None,
    allowed_types: Sequence[MemoryType] | None = None,
    now: datetime | None = None,
) -> list[MergedSourceDraft]:
    """按同一事项合并输入记忆；指定目标类型时返回一条覆盖全部输入的同类型草稿。"""
    inputs = _merge_inputs(items)
    if target_type is not None:
        if target_type not in TYPES or any(item.type != target_type for item in inputs.values()):
            raise ValueError("定向合并的输入类型必须与目标类型一致")
        types = (target_type,)
    else:
        types = TYPES if allowed_types is None else tuple(dict.fromkeys(allowed_types))
        if not types or not set(types) <= set(TYPES):
            raise ValueError("允许的合并类型必须为记忆类型的非空子集")
    rendered, reverse = _render_items(inputs, now, config, derived=False)
    rows = invoke(
        llm,
        "source_memory_merge",
        {"target_type": target_type, "items": rendered},
        config,
        hooks=hooks,
        content_types=types,
        validator=partial(
            _validate_source_merge, targeted=target_type is not None, types=types, handles=set(reverse), config=config
        ),
    )
    drafts = []
    for row in rows:
        refs = [mid for handle, mid in reverse.items() if handle in row["from_refs"]]
        details = None
        if row["type"] == "fact":
            details = _fact_details(row, [inputs[mid].body for mid in refs], config)
        body = MemoryBody(content=row["content"], conditions=row.get("conditions"), details=details)
        drafts.append(MergedSourceDraft(type=row["type"], body=body, from_refs=refs))
    return drafts


def _validate_derived_merge(
    value: Any,
    *,
    target_type: MemoryType,
    sources: list[dict[str, Any]],
    minimum: int,
    config: AlgorithmConfig,
) -> dict[str, Any]:
    """校验派生正文和从可用支撑源中选出的去重引用。"""
    row = _object(value, ("merged_memory",))["merged_memory"]
    _object(row, ("type", "content", "from_refs"), ("conditions",))
    body = _body({k: v for k, v in row.items() if k != "from_refs"}, (target_type,), config)
    refs = _ids(row["from_refs"], deduplicate=True)
    validate_evidence(refs, sources, minimum)
    return {**body, "from_refs": refs}


def merge_derived_memories(
    target_type: MemoryType,
    derive_mode: DeriveMode,
    items: Sequence[_MergeItem],
    candidate_sources: Sequence[MemoryItem],
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
    behavior_vectors: dict[str, list[float]] | None = None,
    content_vectors: dict[str, list[float]] | None = None,
    min_sources: int | None = None,
    now: datetime | None = None,
) -> MergedDerivedDraft:
    """合并同类型派生结论并重选支撑源，跨域重选不满足双阈值时复验新候选的原始证据。"""
    if target_type not in ("user_profile", "experience") or derive_mode not in ("in_domain", "cross_domain"):
        raise ValueError("派生合并的目标类型或派生模式无效")
    if derive_mode == "cross_domain" and target_type != "experience":
        raise ValueError("跨域派生合并仅支持经验记忆")
    if derive_mode == "cross_domain" and (behavior_vectors is None or content_vectors is None):
        raise ValueError("合并跨域证据必须传入行为和正文向量映射")
    inputs = _merge_inputs(items)
    if any(item.type != target_type or item.layer != "derived" for item in inputs.values()):
        raise ValueError("待合并的条目必须为目标类型的派生记忆")
    minimum = config.dream_min_sources if min_sources is None else min_sources
    if type(minimum) is not int or minimum < 2:
        raise ValueError("派生合并支撑源数量门槛必须为不小于 2 的整数")
    sources = _source_map(candidate_sources)
    if len(sources) < minimum:
        raise ValueError("派生合并的不同支撑源数量不足")
    rendered, _ = _render_items(inputs, now, config, derived=True)
    payload_sources, reverse = _source_payload(sources)
    row = invoke(
        llm,
        "derive_memory_merge",
        {"target_type": target_type, "derive_mode": derive_mode, "items": rendered, "sources": payload_sources},
        config,
        hooks=hooks,
        content_types=(target_type,),
        validator=partial(
            _validate_derived_merge, target_type=target_type, sources=payload_sources, minimum=minimum, config=config
        ),
    )
    refs = [reverse[handle] for handle in row["from_refs"]]
    if derive_mode == "cross_domain" and not _has_cross_evidence(
        refs, sources, behavior_vectors, content_vectors, config
    ):
        candidate = inputs.get("candidate")
        fallback = candidate.from_refs if candidate is not None else []
        if (
            len(fallback) < minimum
            or not set(fallback) <= sources.keys()
            or not _has_cross_evidence(fallback, sources, behavior_vectors, content_vectors, config)
        ):
            raise ValueError("重选的支撑源与候选原始支撑源均未满足跨域证据要求")
        refs = fallback
    body = MemoryBody(content=row["content"], conditions=row.get("conditions"))
    return MergedDerivedDraft(body=body, from_refs=refs)
