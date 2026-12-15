"""生成待写入的源记忆候选，或在平台提供的召回范围内判定新增、更新与跳过。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial

from .session import _details, _extract_candidates, _normalized, _redact, _validate_date
from ..clustering.vectors import normalize
from ..config import AlgorithmConfig
from ..models import TYPES, MemoryBody, MemoryCandidate, MemoryItem, MemoryType, ResolveDecision, _body
from ..output_fallbacks import record_output_fallback
from ..prompt_loader import (
    PromptValidationError,
    _choice,
    _is_empty_optional,
    _object,
    _string,
    build_short_handles,
    invoke,
)
from ..runtime import LLMInvoker, RuntimeHooks


def write_memory(
    user_id: str,
    content: str,
    config: AlgorithmConfig,
    *,
    type: MemoryType | None = None,
    details: str | None = None,
    conditions: str | None = None,
    write_date: str | None = None,
    source_session_ids: Sequence[str] = (),
    llm: LLMInvoker | None = None,
    hooks: RuntimeHooks | None = None,
) -> list[MemoryCandidate]:
    """指定类型时校验结构并返回单条候选，否则调用模型从纯文本抽取零到多条候选。

    纯文本抽取默认以当前 UTC 日期为基准，空字符串表示日期未知。
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("写入正文必须是非空字符串")
    marker = config.text("[已脱敏]", "[redacted]")
    if type is not None:
        fields = _body({"type": type, "content": content, "conditions": conditions}, TYPES, config)
        cleaned_details = None
        if not _is_empty_optional(details):
            if type != "fact":
                raise ValueError("仅事实允许携带明细")
            cleaned_details = _details([_redact(_string(details), None, marker)], config, deduplicate=False)
        body = MemoryBody(content=fields["content"], conditions=fields.get("conditions"), details=cleaned_details)
        body.check(type, config)
        return [
            MemoryCandidate(
                layer="source",
                type=type,
                source_type="user_write",
                user_id=user_id,
                body=body,
                source_session_ids=list(dict.fromkeys(source_session_ids)),
            )
        ]

    if not _is_empty_optional(details) or not _is_empty_optional(conditions):
        raise ValueError("写入明细或适用条件时必须指定记忆类型")
    if llm is None:
        raise ValueError("纯文本写入必须提供模型回调")
    effective_date = datetime.now(UTC).date().isoformat() if write_date is None else write_date
    if effective_date == "":
        effective_date = None
    _validate_date(effective_date)
    return _extract_candidates(
        {"write_date": effective_date, "content": _redact(content, None, marker)},
        user_id,
        "user_write",
        source_session_ids,
        config,
        llm=llm,
        hooks=hooks,
    )


_IGNORABLE_RESOLVE_EXTRA_KEYS = frozenset(
    {"content", "thought", "thoughts", "thinking", "reason", "reasoning", "explanation", "details", "conditions"}
)


def _validate_decision(value, *, handles: dict[str, str]) -> ResolveDecision:
    """只接受本次召回的短句柄，新增不能指定目标，更新必须指定目标。"""
    if type(value) is not dict:
        raise PromptValidationError("消解结果必须是 JSON 对象")
    extras = value.keys() - {"action", "target"}
    if extras and all(isinstance(key, str) and key.strip().lower() in _IGNORABLE_RESOLVE_EXTRA_KEYS for key in extras):
        record_output_fallback("ignore_resolve_extra_keys")
        value = {key: val for key, val in value.items() if key not in extras}
    _object(value, ("action", "target"))
    action = _choice(value["action"], ("ADD", "UPDATE", "SKIP"))
    target = value["target"]
    if target is None:
        if action == "UPDATE":
            raise PromptValidationError("更新必须指定召回目标")
    elif action == "ADD" or _string(target) not in handles:
        raise PromptValidationError("消解目标不符合动作或超出本次召回范围")
    return ResolveDecision(action=action, target_memory_id=handles[target] if target is not None else None)


def _body_key(body: MemoryBody) -> tuple[str, str, str]:
    """正文、条件及明细均须在空白归一后相同，才视为完全重复。"""
    return _normalized(body.content), _normalized(body.conditions or ""), _normalized(body.details or "")


def _ranked_matches(candidate: MemoryCandidate, recalled_matches: Sequence[MemoryItem], top_k: int) -> list[MemoryItem]:
    """按平台召回顺序去重并校验同层同类型，避免错误披露其他记忆。"""
    ranked = {}
    for raw in recalled_matches:
        item = MemoryItem.model_validate(raw)
        if item.layer != candidate.layer or item.type != candidate.type:
            raise ValueError("召回记忆须与候选同层同类型")
        if item.body is None:
            raise ValueError("召回记忆必须提供正文")
        ranked.setdefault(item.memory_id, item)
        if len(ranked) == top_k:
            break
    return list(ranked.values())


def resolve_memory(
    candidate: MemoryCandidate,
    candidate_vector: Sequence[float],
    recalled_matches: Sequence[MemoryItem],
    match_vectors: dict[str, list[float]],
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
) -> ResolveDecision:
    """对同层同类候选做去重和相似度过滤，仅返回决策，合并与提交由平台执行。"""
    if candidate.layer not in ("source", "derived") or candidate.type not in TYPES or candidate.body is None:
        raise ValueError("消解候选必须提供层级、类型和正文")
    candidate.body.check(candidate.type, config)
    ranked = _ranked_matches(candidate, recalled_matches, config.resolve_top_k)
    expected = _body_key(candidate.body)
    for item in ranked:
        if _body_key(item.body) == expected:
            return ResolveDecision(action="SKIP", target_memory_id=item.memory_id)

    # 与原仓消解一致，单条召回用标量计算，安装聚类加速依赖不改变消解阈值判断。
    query = normalize(candidate_vector, use_numpy=False)
    matches = []
    for item in ranked:
        vector = normalize(match_vectors.get(item.memory_id, ()), use_numpy=False)
        if query is not None and vector is not None:
            if len(query) != len(vector):
                raise ValueError("向量维度不一致")
            if sum(a * b for a, b in zip(query, vector, strict=True)) < config.resolve_min_sim:
                continue
        matches.append(item)
    if not matches:
        return ResolveDecision(action="ADD", target_memory_id=None)

    handles, reverse = build_short_handles([item.memory_id for item in matches], "m")
    payload = {
        "layer": candidate.layer,
        "candidate": {"type": candidate.type, **candidate.body.model_dump(exclude_none=True)},
        "matches": [
            {"type": item.type, **item.body.model_dump(exclude_none=True), "memory_id": handles[item.memory_id]}
            for item in matches
        ],
    }
    return invoke(
        llm,
        "memory_resolve",
        payload,
        config,
        validator=partial(_validate_decision, handles=reverse),
        hooks=hooks,
    )
