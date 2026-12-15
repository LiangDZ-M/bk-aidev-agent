"""使用固定时间与同步模型替身验证合并、派生和复核契约。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from aidev_memory.config import AlgorithmConfig
from aidev_memory.models import DreamSourceGroup, MemoryBody, MemoryCandidate, MemoryItem
from aidev_memory.runtime import LLMError, RuntimeHooks
from aidev_memory.tools.dream import derive_memories, extract_behavior_pattern, review_derived_memory
from aidev_memory.tools.merge import merge_derived_memories, merge_source_memories

NOW = datetime(2026, 2, 1, tzinfo=UTC)
CONFIG = AlgorithmConfig(max_retries=0)
BEHAVIOR = {"源甲": [1.0, 0.0], "源乙": [1.0, 0.0], "源丙": [1.0, 0.0]}
CONTENT = {"源甲": [1.0, 0.0], "源乙": [1.0, 0.0], "源丙": [0.0, 1.0]}


def _source(mid: str, text: str, details: str | None = None) -> MemoryItem:
    """创建测试用的源记忆。"""
    return MemoryItem(
        memory_id=mid,
        layer="source",
        type="fact" if details else "experience",
        body=MemoryBody(content=text, details=details),
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        access_count=2,
    )


def _derived(*, cross: bool = False) -> MemoryItem:
    """构造原始证据之一已失效的派生记忆。"""
    return MemoryItem(
        memory_id="派生旧版本",
        layer="derived",
        type="experience",
        body=MemoryBody(content="先核对再提交"),
        derive_mode="cross_domain" if cross else "in_domain",
        from_refs=["源甲", "已失效源"],
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
    )


def _experiences() -> list[MemoryItem]:
    """前两条正文向量相同，第三条可与任一条构成跨域证据对。"""
    return [_source("源甲", "核对日期"), _source("源乙", "核对时间"), _source("源丙", "验证环境")]


def test_targeted_merge_orders_refs_and_combines_details() -> None:
    """新候选没有创建时间；原始明细按时间排序，合并后重复片段只出现一次。"""
    old = _source("事实旧版本", "旧计划", "甲\n---\n乙")
    candidate = MemoryCandidate(
        layer="source",
        type="fact",
        source_type="user_write",
        user_id="用户",
        body=MemoryBody(content="新计划", details="乙\n---\n丙"),
    )
    llm = Mock(return_value=json.dumps({"type": "fact", "content": "计划", "from_refs": ["candidate", "m1"]}))
    (draft,) = merge_source_memories(
        [("candidate", candidate), (old.memory_id, old)], CONFIG, target_type="fact", now=NOW, llm=llm
    )
    assert draft.from_refs == ["事实旧版本", "candidate"]
    assert draft.body.details == "甲\n---\n乙\n---\n丙"
    request = llm.call_args.args[0]
    assert request.prompt_name == "source_memory_merge"
    assert request.user_prompt.index("旧计划") < request.user_prompt.index("新计划")
    assert "事实旧版本" not in request.user_prompt
    assert "2026-02-01T00:00:00Z" in request.user_prompt
    assert "access_count=2" in request.user_prompt and "score=0.30" in request.user_prompt


def test_source_merge_disjoint_groups_and_details_redaction() -> None:
    """自由合并允许空结果，禁止跨组重复引用，模型输出的事实明细要脱敏。"""
    items = [(item.memory_id, item) for item in _experiences()]
    row = {"type": "fact", "content": "核对事项", "details": "token=示例值", "from_refs": ["m1", "m2"]}
    llm = Mock(return_value=json.dumps({"memories": [row]}))
    (draft,) = merge_source_memories(items, CONFIG, allowed_types=["fact"], llm=llm)
    assert draft.body.details == "token=[已脱敏]"
    assert draft.from_refs == ["源甲", "源乙"]
    llm.return_value = json.dumps({"memories": [row, {**row, "from_refs": ["m2", "m3"]}]})
    with pytest.raises(LLMError):
        merge_source_memories(items, CONFIG, llm=llm)
    llm.return_value = '{"memories":[]}'
    assert merge_source_memories(items, CONFIG, llm=llm) == []
    with pytest.raises(LLMError):
        merge_source_memories(items, CONFIG, target_type="experience", llm=llm)


@pytest.mark.parametrize(
    ("selection", "expected"),
    [(["m1", "m2"], ["源乙", "源丙"]), (["m3", "m1", "m1"], ["源丙", "源甲"])],
)
def test_derived_merge_selects_or_restores_cross_evidence(selection: list[str], expected: list[str]) -> None:
    """跨域合并优先使用模型选出的达标证据，未达标时仅回退至候选自身的有效证据。"""
    old = _derived(cross=True)
    candidate = MemoryCandidate(
        layer="derived",
        type="experience",
        user_id="用户",
        source_type="auto_dream",
        derive_mode="cross_domain",
        body=MemoryBody(content="先验证再操作"),
        from_refs=["源乙", "源丙"],
    )
    items = [(old.memory_id, old), ("candidate", candidate)]
    row = {"type": "experience", "content": "操作前核实", "from_refs": selection}
    llm = Mock(return_value=json.dumps({"merged_memory": row}))
    sources = _experiences()
    draft = merge_derived_memories(
        "experience",
        "cross_domain",
        items,
        [sources[0], *sources],
        CONFIG,
        now=NOW,
        behavior_vectors=BEHAVIOR,
        content_vectors=CONTENT,
        llm=llm,
    )
    assert draft.from_refs == expected
    assert draft.body.content == "操作前核实"
    request = llm.call_args.args[0]
    assert request.prompt_name == "derive_memory_merge"
    assert "d1" in request.user_prompt and "candidate" in request.user_prompt
    assert "派生旧版本" not in request.user_prompt and "源甲" not in request.user_prompt
    with pytest.raises(ValueError, match="跨域证据"):
        merge_derived_memories("experience", "cross_domain", items, sources, CONFIG, now=NOW, llm=llm)
    llm.assert_called_once()


@pytest.mark.parametrize("pattern", [None, "事前核实"])
def test_behavior_allows_null_and_rejects_fact(pattern: str | None) -> None:
    """无行为模式仍然返回草稿；事实源在调用前拒绝。"""
    llm = Mock(return_value=json.dumps({"behavior_pattern": pattern}))
    draft = extract_behavior_pattern(_experiences()[0], CONFIG, llm=llm)
    assert draft.memory_id == "源甲" and draft.behavior_pattern == pattern
    assert "源甲" not in llm.call_args.args[0].user_prompt
    with pytest.raises(ValueError):
        extract_behavior_pattern(_source("事实", "时间", "周三"), CONFIG, llm=llm)
    llm.assert_called_once()


def test_derive_filters_invalid_rows_and_preserves_group_order() -> None:
    """还原证据组顺序，不带出事实明细，单条非法证据不影响其他结论。"""
    group = DreamSourceGroup(derive_mode="in_domain", target_types=["experience"], sources=["源乙", "源甲"])
    sources = [_source("源甲", "核对时间", "不可发送的原始明细"), _source("源乙", "核对地点")]
    row = {"type": "experience", "content": "核实日程", "conditions": "开会前", "from_refs": ["m1", "m2"]}
    llm = Mock(return_value=json.dumps({"memories": [{**row, "from_refs": ["m1"]}, row, {**row, "type": "fact"}]}))
    attempts = []
    hooks = RuntimeHooks(on_llm_attempt=attempts.append)
    assert derive_memories(group, sources, "用户", CONFIG, min_sources=3, llm=llm) == []
    llm.assert_not_called()
    (candidate,) = derive_memories(group, sources, "用户", CONFIG, llm=llm, hooks=hooks)
    assert candidate.from_refs == ["源乙", "源甲"]
    assert candidate.user_id == "用户" and candidate.source_type == "auto_dream"
    assert candidate.layer == "derived" and candidate.body.conditions == "开会前"
    assert "不可发送的原始明细" not in llm.call_args.args[0].user_prompt
    assert "drop_invalid_items" in attempts[0].fallbacks_applied
    with pytest.raises(ValueError):
        derive_memories(group, sources[:1], "用户", CONFIG, llm=llm)
    with pytest.raises(ValueError):
        derive_memories(group, sources, "用户", CONFIG, min_sources=1, llm=llm)
    llm.assert_called_once()


def test_review_checks_cross_evidence_before_and_after_decision() -> None:
    """跨域前置和选后复验不达标时都不调用改写。"""
    # 按真实 ID 排序后，句柄依次指向源丙、源乙、源甲。
    llm = Mock(return_value=json.dumps({"action": "UPDATE", "from_refs": ["m2", "m3"], "reason": "证据变化"}))
    derived = _derived(cross=True)
    sources = _experiences()
    with pytest.raises(ValueError, match="跨域证据"):
        review_derived_memory(derived, sources, CONFIG, behavior_vectors=BEHAVIOR, llm=llm)
    kwargs = {"behavior_vectors": BEHAVIOR, "content_vectors": CONTENT, "llm": llm}
    assert review_derived_memory(derived, sources[:2], CONFIG, **kwargs).action == "INVALIDATE"
    llm.assert_not_called()
    plan = review_derived_memory(derived, sources, CONFIG, **kwargs)
    assert plan.action == "INVALIDATE" and not plan.selected_from_refs and plan.replacement_body is None
    llm.assert_called_once()


def test_review_update_rewrites_only_selected_sources() -> None:
    """改写仅接收选中的源；旧引用中已失效的版本不能出现在模型输入。"""
    llm = Mock(
        side_effect=[
            json.dumps({"action": "UPDATE", "from_refs": ["m3", "m1"], "reason": "校正范围"}),
            json.dumps({"replacement": {"content": "核对后提交", "conditions": "上线前"}}),
        ]
    )
    attempts = []
    hooks = RuntimeHooks(on_llm_attempt=attempts.append)
    plan = review_derived_memory(_derived(), _experiences(), CONFIG, llm=llm, hooks=hooks)
    assert plan.action == "UPDATE" and plan.selected_from_refs == ["源甲", "源丙"]
    assert plan.replacement_body == MemoryBody(content="核对后提交", conditions="上线前")
    decision, rewrite = [call.args[0] for call in llm.call_args_list]
    assert (decision.prompt_name, rewrite.prompt_name) == ("dream_review", "dream_review_rewrite")
    assert "已失效源" not in decision.user_prompt and "from_refs=m3" in decision.user_prompt
    assert "核对时间" not in rewrite.user_prompt
    assert "fill_review_rewrite_type" in attempts[-1].fallbacks_applied


def test_review_failure_is_distinct_from_insufficient_evidence() -> None:
    """数量不足时直接失效，模型调用失败时抛异常，保留时无需改写。"""
    llm = Mock(return_value="无效输出")
    derived = _derived()
    sources = _experiences()[:2]
    assert review_derived_memory(derived, [sources[0]] * 2, CONFIG, llm=llm).action == "INVALIDATE"
    llm.assert_not_called()
    with pytest.raises(LLMError):
        review_derived_memory(derived, sources, CONFIG, llm=llm)
    llm.return_value = json.dumps({"action": "RETAIN", "from_refs": ["m1", "m2"], "reason": "证据充分"})
    plan = review_derived_memory(derived, sources, CONFIG, llm=llm)
    assert plan.action == "RETAIN" and plan.replacement_body is None
    assert llm.call_count == 2


@pytest.mark.parametrize(("action", "refs"), [("INVALIDATE", []), ("UPDATE", ["m1"]), ("RETAIN", ["m2"])])
def test_review_invalidates_without_rewrite(action: str, refs: list[str]) -> None:
    """显式失效或复验选中的支撑源不足时，统一清空引用和替换正文。"""
    llm = Mock(return_value=json.dumps({"action": action, "from_refs": refs, "reason": "证据不足"}))
    plan = review_derived_memory(_derived(), _experiences(), CONFIG, llm=llm)
    assert plan.action == "INVALIDATE"
    assert plan.selected_from_refs == [] and plan.replacement_body is None
    llm.assert_called_once()
