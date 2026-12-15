"""使用模拟模型调用验证目录规划、拆分、发布和常驻渲染。"""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from aidev_memory.catalog_models import (
    CatalogDomain,
    CatalogSnapshot,
    CatalogTopic,
    CatalogWorkTree,
    TopicSpec,
    TopicSplitDecision,
)
from aidev_memory.config import AlgorithmConfig
from aidev_memory.models import MemoryBody, MemoryItem
from aidev_memory.runtime import RuntimeHooks
from aidev_memory.tools.catalog import (
    ToolHandleMap,
    finalize_catalog_snapshot,
    plan_catalog_assignments,
    propose_topic_split,
    render_catalog_summary,
)

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_CONFIG = AlgorithmConfig(max_retries=0)
_PLAN = '{"assignments":[{"domain":"A & B","topic":"开发-规范","memory_ids":["m1"]}]}'
_TOPIC = '{"update":true,"summary":"主题摘要"}'
_DOMAIN = '{"update":true,"summary":"领域摘要"}'
_KEEP = '{"update":false}'


def _memory(mid: str, content: str = "测试正文") -> MemoryItem:
    """生成不包含真实数据的事实记忆。"""
    return MemoryItem(
        memory_id=mid,
        type="fact",
        layer="source",
        body=MemoryBody(content=content, details="不可传入模型的明细"),
        created_at=_NOW,
    )


def _baseline(count: int = 1) -> CatalogSnapshot:
    """构造带多条主题的单域基线，便于测试裁剪和增量更新。"""
    topics = [
        CatalogTopic(
            topic_id=f"topic-{idx}",
            domain_id="domain-id",
            name=f"主题{idx}",
            summary="第一句。第二句！" * 10,
            memory_ids=[f"mem-{idx}"],
        )
        for idx in range(count)
    ]
    domain = CatalogDomain(
        domain_id="domain-id",
        name="领域",
        summary="旧摘要。",
        topic_ids=[topic.topic_id for topic in topics],
    )
    return CatalogSnapshot(snapshot_id="base", user_id="u", domains=[domain], topics=topics, created_at=_NOW)


def test_plan_rolls_forward_and_reuses_names() -> None:
    """批间传递可序列化工作树，只为新增节点初始化摘要，最终按需刷新。"""
    original = CatalogWorkTree()
    llm = Mock(side_effect=[_PLAN, _TOPIC, _DOMAIN, _PLAN.replace("A & B", "a and b").replace("开发-规范", "开发规范")])
    first = plan_catalog_assignments(original, "ordinary", [_memory("real-first")], _CONFIG, llm=llm)
    assert not original.domains
    restored = CatalogWorkTree.model_validate_json(first.tree.model_dump_json())
    second = plan_catalog_assignments(restored, "ordinary", [_memory("real-second")], _CONFIG, llm=llm)
    assert not second.unassigned_ids
    assert len(second.tree.domains) == len(second.tree.topics) == 1
    assert second.tree.new_topic_ids == second.tree.grown_topic_ids == set(second.tree.topics)
    assert [call.args[0].prompt_name for call in llm.call_args_list] == [
        "catalog_update_plan",
        "catalog_update_topic",
        "catalog_update_domain",
        "catalog_update_plan",
    ]
    for call in llm.call_args_list:
        assert "real-" not in call.args[0].user_prompt
        assert "不可传入模型的明细" not in call.args[0].user_prompt
    assert "主题摘要" in llm.call_args.args[0].user_prompt
    assert "领域摘要" in llm.call_args.args[0].user_prompt
    records = {mid: _memory(mid) for mid in ("real-first", "real-second")}
    refresh = Mock(return_value=_KEEP)
    result = finalize_catalog_snapshot(second.tree, "u", records, [], set(records), _CONFIG, llm=refresh)
    assert result.changed
    assert result.snapshot.topics[0].memory_ids == sorted(records)
    assert refresh.call_count == 1
    assert refresh.call_args.args[0].prompt_name == "catalog_update_topic"


def test_plan_partial_after_retries_and_full_failure() -> None:
    """最后一次错误携带合法分组时保留唯一分配项，摘要失败则退回首条正文。"""
    config = AlgorithmConfig(max_retries=1)
    llm = Mock(side_effect=[TimeoutError(), _PLAN, "{}", "{}", "{}", "{}"])
    items = [_memory("kept"), _memory("pending")]
    result = plan_catalog_assignments(CatalogWorkTree(), "ordinary", items, config, llm=llm)
    assert result.unassigned_ids == ["pending"]
    assert next(iter(result.tree.topics.values())).memory_ids == ["kept"]
    assert next(iter(result.tree.domains.values())).summary == "测试正文"
    assert llm.call_count == 6
    failed = plan_catalog_assignments(CatalogWorkTree(), "ordinary", items, _CONFIG, llm=Mock(side_effect=TimeoutError))
    assert failed.unassigned_ids == ["kept", "pending"]
    assert not failed.tree.topics


def test_profile_pool_and_fallback() -> None:
    """画像只能进入唯一固定域，规划时隐藏普通领域，摘要耗尽保留默认文案。"""
    tree = CatalogWorkTree.from_snapshot(_baseline())
    item = MemoryItem(memory_id="profile-id", layer="derived", type="user_profile", body=MemoryBody(content="偏好"))
    llm = Mock(side_effect=['{"assignments":[{"topic":"偏好","memory_ids":["m1"]}]}', _TOPIC, "{}"])
    with pytest.raises(ValueError):
        plan_catalog_assignments(tree, "ordinary", [item], _CONFIG, llm=llm)
    result = plan_catalog_assignments(tree, "profile", [item], _CONFIG, llm=llm)
    prompt = llm.call_args_list[0].args[0].user_prompt
    assert "旧摘要" not in prompt and _CONFIG.profile_domain_name in prompt
    snapshot = finalize_catalog_snapshot(result.tree, "u", {}, [], {"mem-0", "profile-id"}, _CONFIG, llm=llm).snapshot
    profiles = [domain for domain in snapshot.domains if domain.is_profile]
    assert len(profiles) == 1
    assert profiles[0].summary == "用户的身份、偏好和习惯。"
    assert snapshot.topics[-1].is_profile


def test_oversize_plan_uses_candidates_and_bisection() -> None:
    """超预算只裁目录，压不下的整批二分，单条仍超限则留待下轮。"""
    tree = CatalogWorkTree.from_snapshot(_baseline(12))
    config = AlgorithmConfig(max_retries=0, catalog_plan_max_prompt_bytes=1800)
    llm = Mock(return_value='{"assignments":[{"domain":"d1","topic":"t1","memory_ids":["m1"]}]}')
    items = [_memory("new-a", "甲" * 300), _memory("new-b", "乙" * 300), _memory("too-big", "丙" * 1000)]
    step = plan_catalog_assignments(tree, "ordinary", items, config, candidate_topic_ids=["topic-8"], llm=llm)
    assert step.unassigned_ids == ["too-big"]
    assert step.tree.topics["topic-8"].memory_ids == ["mem-8", "new-a", "new-b"]
    assert llm.call_count == 2
    for call, text in zip(llm.call_args_list, ("甲", "乙"), strict=True):
        prompt = call.args[0].user_prompt
        assert "主题8" in prompt and "主题0" not in prompt
        assert text * 300 in prompt
        assert len(prompt.encode()) <= config.catalog_plan_max_prompt_bytes


def test_tree_governance_and_split() -> None:
    """增量只处理增长主题，原位替换后大小立即可见，二分保持同层顺序。"""
    baseline = _baseline(2)
    tree = CatalogWorkTree.from_snapshot(baseline)
    tree.replace_topic_members("topic-0", removed=["mem-0"], added=["left", "right"])
    assert not tree.oversized_topics(threshold=1, mode="incremental")
    (topic,) = tree.oversized_topics(threshold=1, mode="rebuild")
    assert topic.allowed_merge_types == ("fact", "experience") and topic.size == 2
    assert tree.sibling_names(topic) == ["主题1"]
    assert not tree.can_split(topic, 2) and tree.can_split(topic, 3)
    left = TopicSpec(name="左", summary="甲")
    right = TopicSpec(name="右", summary="乙")
    with pytest.raises(ValueError):
        tree.apply_topic_split(topic.topic_id, left, ["left"], right, ["left"])
    tree.apply_topic_split(topic.topic_id, left, ["left"], right, ["right"])
    assert "topic-0" not in tree.topics
    assert len(tree.new_topic_ids) == 2
    assert [tree.topics[tid].name for tid in tree.domains["domain-id"].topic_ids] == ["左", "右", "主题1"]
    assert baseline.topics[0].memory_ids == ["mem-0"]
    llm = Mock(return_value=_DOMAIN)
    result = finalize_catalog_snapshot(
        tree, "u", {}, [], {"left", "right", "mem-1"}, _CONFIG, baseline=baseline, llm=llm
    )
    assert result.changed and result.snapshot.domains[0].summary == "领域摘要"
    assert llm.call_count == 1 and llm.call_args.args[0].prompt_name == "catalog_update_domain"


def test_split_sampling_and_validation() -> None:
    """等距抽样不要求层级，不传原始标识和条件；归一化重名时拒绝拆分。"""
    items = [
        MemoryItem(
            memory_id=f"sample-{idx}",
            type="experience",
            body=MemoryBody(content=f"序号{idx:02d}：" + "x" * 190, conditions="不参与拆分"),
            created_at=_NOW + timedelta(days=idx),
        )
        for idx in reversed(range(49))
    ]
    answer = {"split": True, "topic_a": {"name": "API", "summary": "甲"}, "topic_b": {"name": "部署", "summary": "乙"}}
    llm = Mock(return_value=json.dumps(answer))
    result = propose_topic_split("开发", items, [], _CONFIG, llm=llm)
    assert result.split and result.topic_a.embed_text == "API\n甲"
    prompt = llm.call_args.args[0].user_prompt
    assert prompt.count("序号") == 25 and prompt.index("序号00") < prompt.index("序号48")
    assert "序号01" not in prompt and "不参与拆分" not in prompt and "sample-" not in prompt
    assert "x" * 180 not in prompt
    assert not propose_topic_split("开发", items, ["ＡＰＩ"], _CONFIG, llm=llm).split
    tiny = AlgorithmConfig(catalog_prompt_max_bytes=1)
    assert propose_topic_split("开发", items, [], tiny, llm=llm) == TopicSplitDecision(split=False)
    assert llm.call_count == 2
    with pytest.raises(ValueError):
        propose_topic_split("开发", [MemoryItem(memory_id="x")], [], _CONFIG, llm=llm)


def test_finalize_pruning_reuse_and_coverage() -> None:
    """基线未变时不重发；删空后仍需完整覆盖，重复和遗漏都阻止发布。"""
    baseline = _baseline()
    tree = CatalogWorkTree.from_snapshot(baseline)
    llm = Mock()
    result = finalize_catalog_snapshot(tree, "u", {}, [], {"mem-0"}, _CONFIG, baseline=baseline, llm=llm)
    assert not result.changed and result.snapshot is baseline
    for pending, expected in [(["mem-0"], {"mem-0"}), ([], {"mem-0", "missing"}), (["a", "a"], {"mem-0", "a"})]:
        with pytest.raises(RuntimeError):
            finalize_catalog_snapshot(tree, "u", {}, pending, expected, _CONFIG, llm=llm)
    empty = CatalogWorkTree.from_snapshot(baseline, removed_ids=["mem-0"])
    result = finalize_catalog_snapshot(empty, "u", {}, ["pending"], {"pending"}, _CONFIG, baseline=baseline, llm=llm)
    assert result.changed and not result.snapshot.domains and not result.snapshot.topics
    assert "未归类" in render_catalog_summary(result.snapshot, _CONFIG)
    llm.assert_not_called()


def test_cancel_and_fatal_errors_propagate() -> None:
    """取消和致命异常不能被目录的业务降级吞掉。"""
    llm = Mock(side_effect=PermissionError("无权限"))
    hooks = RuntimeHooks(check_cancelled=Mock(side_effect=RuntimeError("已取消")))
    with pytest.raises(RuntimeError, match="已取消"):
        plan_catalog_assignments(CatalogWorkTree(), "ordinary", [_memory("a")], _CONFIG, llm=llm, hooks=hooks)
    llm.assert_not_called()
    hooks = RuntimeHooks(fatal_exceptions=(PermissionError,))
    with pytest.raises(PermissionError):
        propose_topic_split("开发", [_memory("a")], [], AlgorithmConfig(), llm=llm, hooks=hooks)
    assert llm.call_count == 1
    tree = CatalogWorkTree.from_snapshot(_baseline())
    tree.topics["topic-0"].refresh = True
    with pytest.raises(PermissionError):
        finalize_catalog_snapshot(tree, "u", {"mem-0": _memory("mem-0")}, [], {"mem-0"}, _CONFIG, llm=llm, hooks=hooks)
    assert llm.call_count == 2


def test_render_budget_ranking_and_handles() -> None:
    """常驻文本按领域排序，短句柄可还原，所有字节边界均不截断多字节字符。"""
    snapshot = _baseline(2).model_copy(update={"unassigned_ids": ["pending"]})
    handles = ToolHandleMap()
    ranked = ["domain-id"]
    full = render_catalog_summary(snapshot, _CONFIG, ranked_domain_ids=ranked, handle_map=handles)
    assert full.startswith("领域 (d1) 旧摘要。\n  主题0 (t1)")
    assert handles.resolve_many(["t1", "t2"], "t") == ["topic-0", "topic-1"]
    with pytest.raises(ValueError):
        handles.resolve("d1", "t")
    assert "catalog_browse" not in full
    assert render_catalog_summary(None, _CONFIG) == ""
    assert render_catalog_summary(snapshot, AlgorithmConfig(catalog_max_bytes=1), max_bytes=999) == ""
    for cap in range(len(full.encode()) + 1):
        text = render_catalog_summary(snapshot, _CONFIG, ranked_domain_ids=ranked, max_bytes=cap, handle_map=handles)
        assert len(text.encode()) <= cap
        assert "�" not in text
