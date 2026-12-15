"""单桶目录的分批归类、主题拆分提案、快照生成与常驻渲染。"""

from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from typing import Any, Literal
from uuid import uuid4

from .catalog_render import ToolHandleMap, render_catalog_summary
from .catalog_summary import catalog_entry, fit_payload, label_nodes
from ..byte_budget import truncate_utf8, utf8_bytes
from ..catalog_models import (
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
from ..config import AlgorithmConfig
from ..models import MemoryItem
from ..output_fallbacks import fallback_catalog_summary
from ..prompt_loader import (
    PartialCatalogPlan,
    PromptValidationError,
    _object,
    _soft_string,
    build_short_handles,
    format_catalog_tree,
    format_user_input,
    invoke,
    normalize_catalog_name,
    validate_catalog_plan,
)
from ..runtime import LLMError, LLMInvoker, RuntimeHooks

__all__ = [
    "ToolHandleMap",
    "finalize_catalog_snapshot",
    "plan_catalog_assignments",
    "propose_topic_split",
    "render_catalog_summary",
]

_Pool = Literal["ordinary", "profile"]
_Outline = list[dict[str, Any]]
_SPLIT_SAMPLE_COUNT = 25
_SPLIT_CONTENT_CHARS = 180


def _outline(
    tree: CatalogWorkTree, pool: _Pool, selected: set[str] | None = None
) -> tuple[_Outline, dict[str, str], dict[str, str]]:
    """只展示当前池的领域，短句柄按展示顺序独立编号。"""
    domains = [domain for domain in tree.domains.values() if domain.is_profile == (pool == "profile")]
    domain_handles, domain_ids = build_short_handles([d.domain_id for d in domains], "d")
    visible = [tid for d in domains for tid in d.topic_ids if selected is None or tid in selected]
    topic_handles, topic_ids = build_short_handles(visible, "t")
    nodes = []
    for domain in domains:
        children = [
            {"topic_id": topic_handles[tid], "name": tree.topics[tid].name, "summary": tree.topics[tid].summary or ""}
            for tid in domain.topic_ids
            if tid in topic_handles
        ]
        nodes.append(
            {
                "domain_id": domain_handles[domain.domain_id],
                "name": domain.name,
                "summary": domain.summary or "",
                "is_profile": domain.is_profile,
                "topics": children,
            }
        )
    return nodes, domain_ids, topic_ids


def _shorten_outline(nodes: _Outline, limit: int) -> _Outline:
    """为每个名称和摘要分配等额字节，最小骨架保留非空字段首字符。"""

    def shorten(node: dict[str, Any]) -> dict[str, Any]:
        labels = {key: truncate_utf8(node[key], limit) or node[key][:1] for key in ("name", "summary")}
        return {**node, **labels}

    return [{**shorten(d), "topics": [shorten(t) for t in d["topics"]]} for d in nodes]


def _planning_context(
    tree: CatalogWorkTree,
    pool: _Pool,
    batch: Sequence[MemoryItem],
    candidates: Sequence[str] | None,
    config: AlgorithmConfig,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str], dict[str, str]] | None:
    """完整保留本批记忆；目录超预算时按候选排序裁剪主题，再二分分配各字段预算。"""
    nodes, domains, topics = _outline(tree, pool)
    handles, memories = build_short_handles([record.memory_id for record in batch], "m")
    payload = {
        "pool": pool,
        "existing_catalog": nodes,
        "new_memories": [catalog_entry(record, handles[record.memory_id]) for record in batch],
    }
    language = config.prompt_language
    size = utf8_bytes(format_user_input("catalog_update_plan", payload, language))
    if size <= config.catalog_plan_max_prompt_bytes:
        return payload, memories, domains, topics

    def tree_size(outline: _Outline) -> int:
        return utf8_bytes(format_catalog_tree(outline, language))

    remaining = config.catalog_plan_max_prompt_bytes - size + tree_size(nodes)
    skeleton = [{**node, "topics": []} for node in nodes]
    if tree_size(_shorten_outline(skeleton, 0)) > remaining:
        return None
    visible = set(topics.values())
    ranked = topics.values() if candidates is None else dict.fromkeys(candidates)
    selected = [tid for tid in ranked if tid in visible][: config.catalog_plan_candidate_topics]
    nodes, domains, topics = _outline(tree, pool, set(selected))
    if tree_size(nodes) > remaining:
        while selected and tree_size(_shorten_outline(nodes, 0)) > remaining:
            selected.pop()
            nodes, domains, topics = _outline(tree, pool, set(selected))
        low, high = 0, remaining
        while low < high:
            mid = (low + high + 1) // 2
            if tree_size(_shorten_outline(nodes, mid)) <= remaining:
                low = mid
            else:
                high = mid - 1
        nodes = _shorten_outline(nodes, low)
    payload["existing_catalog"] = nodes
    return payload, memories, domains, topics


def _ensure_domain(tree: CatalogWorkTree, name: str, pool: _Pool, config: AlgorithmConfig) -> CatalogWorkDomain:
    """画像池复用唯一固定域，普通池按全树归一化名称复用。"""
    profile = pool == "profile"
    key = normalize_catalog_name(name)
    for domain in tree.domains.values():
        if domain.is_profile == profile and (profile or normalize_catalog_name(domain.name) == key):
            return domain
    domain = CatalogWorkDomain(
        domain_id=uuid4().hex,
        name=config.profile_domain_name if profile else name,
        is_profile=profile,
        summary=fallback_catalog_summary(None, [], name, config, fixed=True) if profile else None,
        refresh=True,
    )
    tree.domains[domain.domain_id] = domain
    return domain


def _ensure_topic(
    tree: CatalogWorkTree, domain: CatalogWorkDomain, ref: str, handles: dict[str, str]
) -> CatalogWorkTopic:
    """优先使用同域句柄，误用跨域句柄时取原名称在目标领域查找。"""
    if ref in handles:
        topic = tree.topics[handles[ref]]
        if topic.domain_id == domain.domain_id:
            return topic
        ref = topic.name
    key = normalize_catalog_name(ref)
    for tid in domain.topic_ids:
        if normalize_catalog_name(tree.topics[tid].name) == key:
            return tree.topics[tid]
    topic = CatalogWorkTopic(
        topic_id=uuid4().hex, domain_id=domain.domain_id, is_profile=domain.is_profile, name=ref, refresh=True
    )
    tree.topics[topic.topic_id] = topic
    tree.new_topic_ids.add(topic.topic_id)
    domain.topic_ids.append(topic.topic_id)
    domain.refresh = True
    return topic


def plan_catalog_assignments(
    tree: CatalogWorkTree,
    pool: _Pool,
    batch_records: Sequence[MemoryItem],
    config: AlgorithmConfig,
    *,
    candidate_topic_ids: Sequence[str] | None = None,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
) -> CatalogPlanStepResult:
    """在工作树副本上规划单批归属，返回更新后的树及本批未归类的记忆标识。"""
    if pool not in ("ordinary", "profile"):
        raise ValueError("目录规划池必须是 ordinary 或 profile")
    for record in batch_records:
        if not record.type or (record.type == "user_profile") != (pool == "profile"):
            raise ValueError("待归类记忆的类型与规划池不一致")
    work = tree.model_copy(deep=True)
    known = {mid for topic in work.topics.values() for mid in topic.memory_ids}
    records = {r.memory_id: r for r in batch_records if r.memory_id not in known}
    if not records:
        return CatalogPlanStepResult(tree=work, unassigned_ids=[])
    profile = _ensure_domain(work, config.profile_domain_name, pool, config) if pool == "profile" else None

    def plan(batch: list[MemoryItem]) -> list[str]:
        context = _planning_context(work, pool, batch, candidate_topic_ids, config)
        if context is None:
            if len(batch) == 1:
                return [batch[0].memory_id]
            # 前半批完成初始摘要后，后半批即可复用刚创建的节点。
            middle = len(batch) // 2
            return plan(batch[:middle]) + plan(batch[middle:])
        payload, memories, domains, topics = context
        try:
            result = invoke(
                llm,
                "catalog_update_plan",
                payload,
                config,
                validator=partial(validate_catalog_plan, payload=payload, config=config),
                hooks=hooks,
                max_payload_bytes=config.catalog_plan_max_prompt_bytes,
            )
        except LLMError as error:
            assignments = error.last_error.valid if isinstance(error.last_error, PartialCatalogPlan) else []
        else:
            assignments = result["assignments"]
        pending = dict(memories)
        for item in assignments:
            ref = item["domain"]
            domain = work.domains[domains[ref]] if ref in domains else _ensure_domain(work, ref, pool, config)
            topic = _ensure_topic(work, domain, item["topic"], topics)
            topic.memory_ids.extend(pending.pop(handle) for handle in item["memory_ids"])
            topic.refresh = True
            work.grown_topic_ids.add(topic.topic_id)
        if assignments:
            label_nodes(work, records, config, llm, hooks, only_new=True)
        return list(pending.values())

    unassigned = plan(list(records.values()))
    if profile is not None and not profile.topic_ids and profile.domain_id not in tree.domains:
        del work.domains[profile.domain_id]
    return CatalogPlanStepResult(tree=work, unassigned_ids=unassigned)


def _sample_topic_members(records: Sequence[MemoryItem]) -> list[dict[str, str]]:
    """按创建时间等距取样，保留首尾样本，仅传短句柄、类型和截短正文。"""
    if any(not r.type or not r.body or not r.body.content.strip() or r.created_at is None for r in records):
        raise ValueError("主题拆分需要记忆类型、正文和创建时间")
    ordered = sorted(records, key=lambda r: (r.created_at, r.memory_id))
    if len(ordered) > _SPLIT_SAMPLE_COUNT:
        span = len(ordered) - 1
        ordered = [ordered[i * span // (_SPLIT_SAMPLE_COUNT - 1)] for i in range(_SPLIT_SAMPLE_COUNT)]
    samples = []
    for idx, item in enumerate(ordered, 1):
        content = item.body.content
        if len(content) > _SPLIT_CONTENT_CHARS:
            content = content[:_SPLIT_CONTENT_CHARS].rstrip() + "…"
        samples.append({"memory_id": f"m{idx}", "type": item.type, "content": content})
    return samples


def _validate_split(value: Any, *, siblings: set[str], config: AlgorithmConfig) -> TopicSplitDecision:
    """校验模型给出的两个原型及其同级名称唯一性。"""
    _object(value, ("split",), ("topic_a", "topic_b"))
    if not isinstance(value["split"], bool):
        raise PromptValidationError("主题拆分标记必须是布尔值")
    if not value["split"]:
        return TopicSplitDecision(split=False)

    def spec(key: str) -> TopicSpec:
        row = _object(value.get(key), ("name", "summary"))
        return TopicSpec(
            name=_soft_string(
                row["name"], config.catalog_name_max_chars, config, short=True, field_name="catalog.topic"
            ),
            summary=_soft_string(
                row["summary"], config.catalog_summary_max_chars, config, field_name="catalog.summary"
            ),
        )

    topic_a, topic_b = spec("topic_a"), spec("topic_b")
    names = {normalize_catalog_name(topic.name) for topic in (topic_a, topic_b)}
    if len(names) != 2 or names & siblings:
        raise PromptValidationError("拆分后的主题名称重复或与已有同级主题重名")
    return TopicSplitDecision(split=True, topic_a=topic_a, topic_b=topic_b)


def propose_topic_split(
    topic_name: str,
    topic_records: Sequence[MemoryItem],
    sibling_topic_names: Sequence[str],
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
) -> TopicSplitDecision:
    """请求同级二分提案，输入超限或重试耗尽时保留原主题。"""
    if not topic_name.strip():
        raise ValueError("原主题名不能为空")
    profile = any(item.type == "user_profile" for item in topic_records)
    if profile and not all(item.type == "user_profile" for item in topic_records):
        raise ValueError("画像和普通记忆不能属于同一主题")
    header = {
        "domain_name": config.profile_domain_name if profile else "",
        "is_profile": profile,
        "topic_name": topic_name,
        "total_count": len(topic_records),
        "sibling_names": list(sibling_topic_names),
    }
    payload = fit_payload("catalog_split_topic", header, "samples", _sample_topic_members(topic_records), config)
    if payload is None:
        return TopicSplitDecision(split=False)
    siblings = {normalize_catalog_name(name) for name in sibling_topic_names}
    try:
        return invoke(
            llm,
            "catalog_split_topic",
            payload,
            config,
            validator=partial(_validate_split, siblings=siblings, config=config),
            hooks=hooks,
            max_payload_bytes=config.catalog_prompt_max_bytes,
        )
    except LLMError:
        return TopicSplitDecision(split=False)


def finalize_catalog_snapshot(
    tree: CatalogWorkTree,
    user_id: str,
    records_by_id: Mapping[str, MemoryItem],
    unassigned_ids: Collection[str],
    expected_active_ids: Collection[str],
    config: AlgorithmConfig,
    *,
    baseline: CatalogSnapshot | None = None,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
) -> CatalogSnapshotResult:
    """验证活跃成员覆盖，清理空节点并刷新摘要。快照内容未变化时复用基线。"""
    if not user_id.strip() or (baseline is not None and baseline.user_id != user_id):
        raise ValueError("用户标识为空或基线快照属于其他用户")
    if baseline is not None and tree.baseline_snapshot_id not in (None, baseline.snapshot_id):
        raise ValueError("工作树与基线快照版本不一致")
    members = [*unassigned_ids, *(mid for topic in tree.topics.values() for mid in topic.memory_ids)]
    unique = set(members)
    if len(unique) != len(members) or unique != set(expected_active_ids):
        raise RuntimeError("目录主题成员和未归类记忆必须无重无漏覆盖全部活跃记忆")
    work = tree.model_copy(deep=True)
    work.prune()
    label_nodes(work, records_by_id, config, llm, hooks)
    domains = [
        CatalogDomain(
            domain_id=domain.domain_id,
            topic_ids=domain.topic_ids,
            is_profile=domain.is_profile,
            name=config.profile_domain_name if domain.is_profile else domain.name,
            summary=domain.summary or "",
        )
        for domain in work.domains.values()
    ]
    topics = [
        CatalogTopic(
            topic_id=topic.topic_id,
            domain_id=topic.domain_id,
            name=topic.name,
            summary=topic.summary or "",
            memory_ids=sorted(topic.memory_ids),
            is_profile=topic.is_profile,
        )
        for topic in work.topics.values()
    ]
    unassigned = sorted(unassigned_ids)
    if baseline is not None and (domains, topics, unassigned) == (
        baseline.domains,
        baseline.topics,
        baseline.unassigned_ids,
    ):
        return CatalogSnapshotResult(snapshot=baseline, changed=False)
    snapshot = CatalogSnapshot(
        snapshot_id=uuid4().hex,
        user_id=user_id,
        domains=domains,
        topics=topics,
        unassigned_ids=unassigned,
        created_at=datetime.now(UTC),
    )
    return CatalogSnapshotResult(snapshot=snapshot, changed=True)
