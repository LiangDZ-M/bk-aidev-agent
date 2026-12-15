"""提取经验行为、归纳派生候选并复核已有结论，不读写平台存储。"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

from ..clustering.dream import has_cross_pair
from ..config import AlgorithmConfig
from ..models import BehaviorDraft, DreamSourceGroup, MemoryBody, MemoryCandidate, MemoryItem, ReviewPlan, _body
from ..output_fallbacks import record_output_fallback
from ..prompt_loader import (
    PromptValidationError,
    _choice,
    _ids,
    _object,
    _soft_string,
    build_short_handles,
    invoke,
    validate_evidence,
)
from ..runtime import LLMInvoker, RuntimeHooks


def _source_map(sources: Sequence[MemoryItem]) -> dict[str, MemoryItem]:
    """按平台提供的顺序保留每个源版本的首次出现，活跃状态由平台过滤。"""
    rows = {}
    for raw in sources:
        source = MemoryItem.model_validate(raw)
        if source.layer != "source" or source.type is None or source.body is None:
            raise ValueError("支撑源必须为提供类型与正文的源记忆")
        rows.setdefault(source.memory_id, source)
    return rows


def _source_payload(sources: dict[str, MemoryItem]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """只传递支撑源的短句柄、类型、正文与适用条件。"""
    handles, reverse = build_short_handles(list(sources), "m")
    rows = [{**source.prompt_fields(), "memory_id": handles[mid]} for mid, source in sources.items()]
    return rows, reverse


def _has_cross_evidence(
    refs: Sequence[str],
    sources: dict[str, MemoryItem],
    behavior_vectors: dict[str, list[float]] | None,
    content_vectors: dict[str, list[float]] | None,
    config: AlgorithmConfig,
) -> bool:
    """只用已选经验源检查行为相似、正文相异的证据对。"""
    ids = [mid for mid in refs if sources[mid].type == "experience"]
    return has_cross_pair(ids, behavior_vectors, content_vectors, config)


def _validate_behavior(value: Any, *, config: AlgorithmConfig) -> str | None:
    """区分合法空结果与非法空白短句。"""
    pattern = _object(value, ("behavior_pattern",))["behavior_pattern"]
    if pattern is None:
        return None
    return _soft_string(pattern, config.behavior_pattern_max_chars, config, field_name="behavior_pattern")


def extract_behavior_pattern(
    source: MemoryItem,
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
) -> BehaviorDraft:
    """从经验源中提取去领域化的行为短句；无可提取行为时返回空模式草稿。"""
    source = MemoryItem.model_validate(source)
    if source.layer != "source" or source.type != "experience" or source.body is None:
        raise ValueError("行为提取需要带正文的经验源记忆")
    pattern = invoke(
        llm,
        "extract_behavior_pattern",
        {"source": {**source.prompt_fields(), "memory_id": "m1"}},
        config,
        hooks=hooks,
        validator=partial(_validate_behavior, config=config),
    )
    return BehaviorDraft(memory_id=source.memory_id, behavior_pattern=pattern)


def _validate_derivation(
    value: Any,
    *,
    sources: list[dict[str, Any]],
    types: tuple[str, ...],
    minimum: int,
    config: AlgorithmConfig,
) -> list[dict[str, Any]]:
    """逐条剔除正文或证据不合法的结论，保留同批通过校验的其他结论。"""
    rows = _object(value, ("memories",))["memories"]
    if not isinstance(rows, list):
        raise PromptValidationError("派生结果 memories 必须为数组")
    results = []
    for row in rows:
        try:
            _object(row, ("type", "content", "from_refs"), ("conditions",))
            body = _body({k: v for k, v in row.items() if k != "from_refs"}, types, config)
            refs = _ids(row["from_refs"])
            validate_evidence(refs, sources, minimum)
        except PromptValidationError:
            record_output_fallback("drop_invalid_items")
            continue
        results.append({**body, "from_refs": refs})
    return results


def derive_memories(
    group: DreamSourceGroup,
    sources: Sequence[MemoryItem],
    user_id: str,
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
    min_sources: int | None = None,
) -> list[MemoryCandidate]:
    """按证据组顺序归纳独立的派生候选，保留每条结论自己的支撑源。"""
    minimum = config.dream_min_sources if min_sources is None else min_sources
    if type(minimum) is not int or minimum < 2:
        raise ValueError("派生支撑源数量门槛必须为不小于 2 的整数")
    group = DreamSourceGroup.model_validate(group)
    source_map = _source_map(sources)
    if not set(group.sources) <= source_map.keys():
        raise ValueError("证据组引用了未提供的源记忆")
    ordered = {mid: source_map[mid] for mid in group.sources}
    if group.derive_mode == "cross_domain" and (
        group.target_types != ["experience"] or any(source.type != "experience" for source in ordered.values())
    ):
        raise ValueError("跨域派生只允许从经验源生成经验记忆")
    if len(ordered) < minimum:
        return []
    payload_sources, reverse = _source_payload(ordered)
    types = tuple(group.target_types)
    rows = invoke(
        llm,
        "dream_derive",
        {"derive_mode": group.derive_mode, "target_types": group.target_types, "sources": payload_sources},
        config,
        hooks=hooks,
        content_types=types,
        validator=partial(_validate_derivation, sources=payload_sources, types=types, minimum=minimum, config=config),
    )
    return [
        MemoryCandidate(
            user_id=user_id,
            layer="derived",
            type=row["type"],
            source_type="auto_dream",
            derive_mode=group.derive_mode,
            body=MemoryBody(content=row["content"], conditions=row.get("conditions")),
            from_refs=[reverse[handle] for handle in row["from_refs"]],
        )
        for row in rows
    ]


def _validate_decision(value: Any, *, sources: list[dict[str, Any]], config: AlgorithmConfig) -> dict[str, Any]:
    """校验复核动作与引用范围，最终数量和跨域门槛由工具复验。"""
    _object(value, ("action", "from_refs", "reason"))
    action = _choice(value["action"], ("RETAIN", "UPDATE", "INVALIDATE"))
    reason = _soft_string(value["reason"], config.reason_max_chars, config, field_name="dream_review.reason")
    refs = _ids(value["from_refs"], allow_empty=True)
    if action == "INVALIDATE":
        if refs:
            raise PromptValidationError("失效判定的支撑源列表必须为空")
    else:
        validate_evidence(refs, sources, 1)
    return {"action": action, "from_refs": refs, "reason": reason}


def _validate_rewrite(value: Any, *, target_type: str, config: AlgorithmConfig) -> MemoryBody:
    """仅允许同类型改写；省略类型时回填原类型并记录兜底。"""
    replacement = _object(value, ("replacement",))["replacement"]
    if isinstance(replacement, dict) and "type" not in replacement and "content" in replacement:
        record_output_fallback("fill_review_rewrite_type")
        replacement = {**replacement, "type": target_type}
    row = _body(replacement, (target_type,), config)
    return MemoryBody(content=row["content"], conditions=row.get("conditions"))


def _invalidate(reason: str) -> ReviewPlan:
    """支撑源失效时不保留引用与替换正文。"""
    return ReviewPlan(action="INVALIDATE", selected_from_refs=[], replacement_body=None, reason=reason)


def review_derived_memory(
    derived: MemoryItem,
    eligible_sources: Sequence[MemoryItem],
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
    behavior_vectors: dict[str, list[float]] | None = None,
    content_vectors: dict[str, list[float]] | None = None,
) -> ReviewPlan:
    """复核派生记忆，先检查可用证据再复验模型选中的证据，仅对确认更新的结论改写正文。"""
    derived = MemoryItem.model_validate(derived)
    if derived.layer != "derived" or derived.type not in ("user_profile", "experience") or derived.body is None:
        raise ValueError("复核目标必须为带正文的派生画像或经验记忆")
    if not derived.from_refs or derived.derive_mode not in ("in_domain", "cross_domain"):
        raise ValueError("派生复核必须提供原始支撑源与派生模式")
    cross = derived.derive_mode == "cross_domain"
    if cross and derived.type != "experience":
        raise ValueError("跨域复核仅支持派生经验记忆")
    sources = _source_map(eligible_sources)
    minimum = 1 if len(derived.from_refs) == 1 else config.dream_min_sources
    if len(sources) < minimum:
        return _invalidate(config.text("不同支撑源数量不足", "Too few distinct supporting sources remain."))
    if cross and (behavior_vectors is None or content_vectors is None):
        raise ValueError("复核跨域证据必须传入行为和正文向量映射，不能用未加载的向量判定失效")
    cross_reason = config.text(
        "支撑源不再满足跨域双相似度阈值", "No supporting pair meets both cross-domain similarity thresholds."
    )
    ids = sorted(sources)
    if cross and not _has_cross_evidence(ids, sources, behavior_vectors, content_vectors, config):
        return _invalidate(cross_reason)

    # 旧版本可能已失效，原引用只展示仍在本次可见源池中的句柄。
    payload_sources, reverse = _source_payload({mid: sources[mid] for mid in ids})
    handles = {mid: handle for handle, mid in reverse.items()}
    previous = {
        **derived.prompt_fields(),
        "memory_id": "d1",
        "from_refs": [handles[mid] for mid in derived.from_refs if mid in handles],
    }
    decision = invoke(
        llm,
        "dream_review",
        {"derive_mode": derived.derive_mode, "derived": previous, "eligible_sources": payload_sources},
        config,
        hooks=hooks,
        validator=partial(_validate_decision, sources=payload_sources, config=config),
    )
    action, reason = decision["action"], decision["reason"]
    if action == "INVALIDATE":
        return _invalidate(reason)
    refs = [reverse[handle] for handle in decision["from_refs"]]
    if len(refs) < minimum:
        return _invalidate(config.text("有效支撑源数量不足", "Too few supporting sources remain."))
    if cross and not _has_cross_evidence(refs, sources, behavior_vectors, content_vectors, config):
        return _invalidate(cross_reason)
    body = None
    if action == "UPDATE":
        by_handle = {row["memory_id"]: row for row in payload_sources}
        selected = [by_handle[handle] for handle in decision["from_refs"]]
        body = invoke(
            llm,
            "dream_review_rewrite",
            {"derived": previous, "reason": reason, "selected_sources": selected},
            config,
            hooks=hooks,
            content_types=(derived.type,),
            validator=partial(_validate_rewrite, target_type=derived.type, config=config),
        )
    return ReviewPlan(action=action, selected_from_refs=refs, replacement_body=body, reason=reason)
