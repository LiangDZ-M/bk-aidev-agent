"""只用包入口与合成记录串联工具，验证宿主侧编排和引用还原。"""

import json
from datetime import UTC, datetime

import aidev_memory as sdk
import pytest

NOW = datetime(2026, 12, 15, tzinfo=UTC)
USER_ID = "demo-user"


def _invoke(request: sdk.LLMRequest) -> str:
    """按任务与输入路由，避免回放依赖调用顺序。"""
    if request.prompt_name == "extract_session_memories":
        assert "完整演练" in request.user_prompt
        return '{"memories":[{"type":"experience","content":"发布前先做完整演练。"}]}'
    if request.prompt_name == "memory_resolve":
        return '{"action":"UPDATE","target":"m1"}'
    if request.prompt_name == "source_memory_merge":
        return '{"type":"experience","content":"发布前在预发做完整演练。","from_refs":["m1","candidate"]}'
    if request.prompt_name == "dream_derive":
        return '{"memories":[{"type":"experience","content":"先演练再执行。","from_refs":["m1","m2"]}]}'
    if request.prompt_name == "catalog_update_plan":
        return '{"assignments":[{"domain":"工作","topic":"发布","memory_ids":["m1","m2","m3"]}]}'
    if request.prompt_name in ("catalog_update_domain", "catalog_update_topic"):
        return '{"update":true,"summary":"发布演练与流程"}'
    raise AssertionError(f"不应调用该任务：{request.prompt_name}")


def _item(mid: str, candidate: sdk.MemoryCandidate) -> sdk.MemoryItem:
    """模拟宿主生成版本并回读；从 JSON 还原统一的时间和记录投影。"""
    return sdk.MemoryItem.model_validate_json(
        json.dumps({"memory_id": mid, "created_at": NOW.isoformat(), **candidate.model_dump(mode="json")})
    )


@pytest.mark.parametrize("language", ["zh", "en"])
def test_session_to_source_update(language: str) -> None:
    """会话候选和旧版本经消解进入定向合并；重放同一输入不改变原记录。"""
    config = sdk.AlgorithmConfig(prompt_language=language, max_retries=0)
    calls = []
    hooks = sdk.RuntimeHooks(on_llm_attempt=calls.append)
    (existing,) = sdk.write_memory(USER_ID, "在预发演练。", config, type="experience")
    old = _item("original-id", existing)
    source = sdk.SessionMessage(message_id="msg", role="user", content="发布前先做完整演练。")
    batch = sdk.extract_session_memories("demo", None, [source], "manual", USER_ID, config, llm=_invoke, hooks=hooks)
    assert batch.consumed_message_ids == ["msg"] and not batch.remaining_messages
    (candidate,) = batch.candidates
    decision = sdk.resolve_memory(
        candidate, [1.0, 0.0], [old], {old.memory_id: [1.0, 0.0]}, config, llm=_invoke, hooks=hooks
    )
    assert decision == sdk.ResolveDecision(action="UPDATE", target_memory_id=old.memory_id)
    pairs = [(old.memory_id, old), ("candidate", candidate)]
    drafts = sdk.merge_source_memories(pairs, config, target_type=candidate.type, now=NOW, llm=_invoke, hooks=hooks)
    assert drafts == sdk.merge_source_memories(pairs, config, target_type=candidate.type, now=NOW, llm=_invoke)
    assert drafts[0].from_refs == ["original-id", "candidate"]
    assert calls[-1].fallbacks_applied == ("wrap_singleton_memory",)
    assert old.body == existing.body and candidate.source_session_ids == ["demo"]


@pytest.mark.parametrize("language", ["zh", "en"])
def test_cross_domain_to_catalog(language: str) -> None:
    """跨域派生后模拟落库，再逐批规划目录、恢复工作树并复用未变化的基线。"""
    config = sdk.AlgorithmConfig(prompt_language=language, max_retries=0)
    records = {}
    for mid, content in (("first-id", "发布前做演练。"), ("second-id", "演讲前先彩排。")):
        (candidate,) = sdk.write_memory(USER_ID, content, config, type="experience")
        records[mid] = _item(mid, candidate)
    behavior = dict.fromkeys(records, [1.0, 0.0])
    vectors = {"first-id": [1.0, 0.0], "second-id": [0.0, 1.0]}
    (group,) = sdk.cluster_cross_domain_experiences(
        ["first-id"], {"first-id": ["second-id"]}, behavior, vectors, config
    )
    (derived,) = sdk.derive_memories(group, list(records.values()), USER_ID, config, llm=_invoke)
    assert derived.from_refs == list(records)
    records["derived-id"] = _item("derived-id", derived)
    batches = sdk.cluster_memories_for_catalog(list(records.values()), vectors, config)
    (ids,) = batches.ordinary_batches
    step = sdk.plan_catalog_assignments(
        sdk.CatalogWorkTree(), "ordinary", [records[mid] for mid in ids], config, llm=_invoke
    )
    tree = sdk.CatalogWorkTree.model_validate_json(step.tree.model_dump_json())
    result = sdk.finalize_catalog_snapshot(
        tree, USER_ID, records, step.unassigned_ids, set(records), config, llm=_invoke
    )
    snapshot = result.snapshot
    assert result.changed and set(snapshot.topics[0].memory_ids) == set(records)
    stable = sdk.finalize_catalog_snapshot(
        sdk.CatalogWorkTree.from_snapshot(snapshot),
        USER_ID,
        {},
        [],
        set(records),
        config,
        baseline=snapshot,
        llm=_invoke,
    )
    assert not stable.changed and stable.snapshot is snapshot
    text = sdk.render_catalog_summary(stable.snapshot, config, max_bytes=512)
    assert "发布演练与流程" in text and len(text.encode()) <= 512
