"""目录提示输入预算和自底向上的节点摘要刷新。"""

from collections.abc import Mapping
from functools import partial
from typing import Any, Literal

from ..byte_budget import utf8_bytes
from ..catalog_models import CatalogWorkTree
from ..config import AlgorithmConfig
from ..models import MemoryItem
from ..output_fallbacks import fallback_catalog_summary
from ..prompt_loader import PromptValidationError, _object, _soft_string, format_user_input, invoke
from ..runtime import LLMError, LLMInvoker, RuntimeHooks


def catalog_entry(record: MemoryItem, handle: str) -> dict[str, str]:
    """只取目录规划与摘要所需字段，不传原文明细。"""
    if not record.layer or not record.type or not record.body or not record.body.content.strip():
        raise ValueError("目录规划与摘要需要记忆的层级、类型和正文")
    row = {"memory_id": handle, "type": record.type, "layer": record.layer, "content": record.body.content}
    if record.body.conditions:
        row["conditions"] = record.body.conditions
    return row


def fit_payload(
    prompt: str,
    header: dict[str, Any],
    key: str,
    rows: list[dict[str, str]],
    config: AlgorithmConfig,
) -> dict[str, Any] | None:
    """优先填完整代表项；首项超限时二分截取正文或摘要的最长可用前缀。"""
    selected: list[dict[str, str]] = []
    payload = {**header, key: selected}

    def fits() -> bool:
        return utf8_bytes(format_user_input(prompt, payload, config.prompt_language)) <= config.catalog_prompt_max_bytes

    text_key = "summary" if key == "topics" else "content"
    for row in rows:
        selected.append(row)
        if fits():
            continue
        selected.pop()
        text = row[text_key]
        if selected or not text.strip():
            continue
        # 纯空白前缀会被格式化成占位符，从首个可见字符开始计量。
        low, high = len(text) - len(text.lstrip()) + 1, len(text)
        sample = row.copy()
        selected.append(sample)
        while low < high:
            mid = (low + high + 1) // 2
            sample[text_key] = text[:mid]
            if fits():
                low = mid
            else:
                high = mid - 1
        sample[text_key] = text[:low]
        if not fits():
            selected.pop()
    return payload if selected else None


def _validate_summary(value: Any, *, previous: str | None, config: AlgorithmConfig) -> str:
    """仅已有摘要时允许模型保持不变。"""
    _object(value, ("update",), ("summary",))
    if not isinstance(value["update"], bool):
        raise PromptValidationError("摘要更新标记必须是布尔值")
    if not value["update"]:
        if previous is None:
            raise PromptValidationError("首次生成必须更新摘要")
        return previous
    return _soft_string(value.get("summary"), config.catalog_summary_max_chars, config, field_name="catalog.summary")


def _summarize(
    kind: Literal["topic", "domain"],
    name: str,
    rows: list[dict[str, str]],
    previous: str | None,
    config: AlgorithmConfig,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None,
    *,
    fixed: bool = False,
) -> str:
    """按节点类型请求摘要，预算不足或重试耗尽时使用确定性摘要。"""
    key = "entries" if kind == "topic" else "topics"
    prompt = f"catalog_update_{kind}"
    payload = fit_payload(prompt, {"name": name, "previous_summary": previous}, key, rows, config)
    if payload is not None:
        try:
            return invoke(
                llm,
                prompt,
                payload,
                config,
                validator=partial(_validate_summary, previous=previous, config=config),
                hooks=hooks,
                max_payload_bytes=config.catalog_prompt_max_bytes,
            )
        except LLMError:
            pass
    return fallback_catalog_summary(previous, rows, name, config, fixed=fixed)


def label_nodes(
    tree: CatalogWorkTree,
    records: Mapping[str, MemoryItem],
    config: AlgorithmConfig,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None,
    *,
    only_new: bool = False,
) -> None:
    """批间只补初始摘要；发布前按成员变化刷新主题，摘要变化再刷新父域。"""
    for topic in tree.topics.values():
        if not topic.memory_ids or (topic.summary is not None and (only_new or not topic.refresh)):
            continue
        entries = []
        for idx, mid in enumerate(sorted(topic.memory_ids), 1):
            record = records.get(mid)
            if record is None or record.memory_id != mid:
                raise ValueError("需要刷新摘要的主题缺少成员记录或记录标识不一致")
            entries.append(catalog_entry(record, f"m{idx}"))
        summary = _summarize("topic", topic.name, entries, topic.summary, config, llm, hooks)
        if summary != topic.summary:
            tree.domains[topic.domain_id].refresh = True
        topic.summary = summary
        topic.refresh = False

    for domain in tree.domains.values():
        if not domain.topic_ids or (domain.summary is not None and (only_new or not domain.refresh)):
            continue
        children = [
            {"topic_id": f"t{idx}", "name": tree.topics[tid].name, "summary": tree.topics[tid].summary or ""}
            for idx, tid in enumerate(domain.topic_ids, 1)
        ]
        name = config.profile_domain_name if domain.is_profile else domain.name
        domain.summary = _summarize(
            "domain", name, children, domain.summary, config, llm, hooks, fixed=domain.is_profile
        )
        domain.refresh = False
