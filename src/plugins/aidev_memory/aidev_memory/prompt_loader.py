"""从 SDK 包内按配置语言加载 YAML，将模板渲染为系统消息，并将业务输入压缩整合为结构化紧凑文本作为用户消息。

调用方提供本步骤的输入、成稿类型、可选的记忆类型规则覆盖和输出校验函数。这里统一检查预算并执行重试。
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from .byte_budget import utf8_bytes
from .output_fallbacks import (
    apply_soft_char_limit,
    record_output_fallback,
)
from .runtime import LLMRequest, invoke_validated

if TYPE_CHECKING:
    from .config import AlgorithmConfig
    from .runtime import LLMInvoker, RuntimeHooks


PROMPT_NAMES = (
    "extract_session_memories",
    "extract_write_memories",
    "memory_resolve",
    "source_memory_merge",
    "derive_memory_merge",
    "extract_behavior_pattern",
    "dream_derive",
    "dream_review",
    "dream_review_rewrite",
    "catalog_update_plan",
    "catalog_update_topic",
    "catalog_update_domain",
    "catalog_split_topic",
)
MEMORY_TYPES_NAME = "memory_types"
_HEADINGS = {
    "zh": (
        "## 角色",
        "## 任务",
        "## 执行标准",
        "## 禁止事项",
        "## 数据格式",
        "## 当前输入",
    ),
    "en": (
        "## Role",
        "## Task",
        "## Guidelines",
        "## Prohibitions",
        "## Data Format",
        "## Current Input",
    ),
}
_LIMITS = {
    "profile_content_max_chars",
    "fact_content_max_chars",
    "experience_content_max_chars",
    "fact_details_max_chars",
    "experience_conditions_max_chars",
    "reason_max_chars",
    "behavior_pattern_max_chars",
    "catalog_name_max_chars",
    "catalog_summary_max_chars",
}
_CONTENT_FORMAT_KEYS = ("common", "user_profile", "fact", "experience")
_PLACEHOLDER = re.compile(r"\{([a-z][a-z0-9_]*)\}")
_BLANK_LINES = re.compile(r"\n{3,}")
_BACKTICK_RUN = re.compile(r"`+")


class PromptValidationError(ValueError):
    """模型数据或引用超出当前阶段的结构约定。"""


def _object(value, required, optional=()):
    """要求对象具备全部必填键，仅允许本阶段列出的可选键。"""
    if type(value) is not dict:
        raise PromptValidationError("要求 JSON 对象")
    if not set(required) <= value.keys() or value.keys() - set(required) - set(optional):
        raise PromptValidationError("缺少必填字段或包含未知字段")
    return value


def _string(value, limit=None):
    """校验非空文本及可选字符上限，返回原字符串。"""
    if type(value) is not str or not value.strip() or (limit is not None and len(value) > limit):
        raise PromptValidationError("要求非空字符串且不超过字符上限")
    return value


def _is_empty_optional(value) -> bool:
    """可选文本字段（如 details / conditions）为 None 或空白字符串时视为未提供。"""
    return value is None or (type(value) is str and not value.strip())


def _soft_string(
    value,
    limit: int,
    config: AlgorithmConfig,
    *,
    short: bool = False,
    field_name: str = "text",
) -> str:
    """校验非空文本；委托 output_fallbacks 统一处理软上限与软截断兜底。"""
    return apply_soft_char_limit(
        value,
        limit,
        config,
        short=short,
        field_name=field_name,
        error_cls=PromptValidationError,
    )


def _choice(value, choices):
    """检查字符串是否属于当前阶段允许的枚举。"""
    if type(value) is not str or value not in choices:
        raise PromptValidationError("不支持该枚举值")
    return value


def _ids(value, *, allow_empty=False, deduplicate=False):
    """校验 ID 数组，按调用约定拒绝重复项或按首次出现顺序去重。"""
    if type(value) is not list or (not allow_empty and not value):
        raise PromptValidationError("标识符列表无效")
    ids = list(dict.fromkeys(_string(item) for item in value))
    if not deduplicate and len(ids) != len(value):
        raise PromptValidationError("标识符重复")
    return ids


def build_short_handles(ids: Sequence[str], prefix: str = "m") -> tuple[dict[str, str], dict[str, str]]:
    """为单次 LLM 调用建立真实 ID 与紧凑短句柄（如 m1/d1/t1）之间的确定性双向映射。"""
    real_to_short: dict[str, str] = {}
    short_to_real: dict[str, str] = {}
    for item_id in ids:
        if item_id in real_to_short:
            continue
        handle = f"{prefix}{len(real_to_short) + 1}"
        real_to_short[item_id] = handle
        short_to_real[handle] = item_id
    return real_to_short, short_to_real


def validate_evidence(
    refs: Sequence[str],
    sources: Sequence[Mapping[str, Any]],
    minimum: int,
) -> None:
    """校验模型返回的支撑源短句柄均来自当前可用源池，且去重后数量达到本次调用门槛。"""
    if not set(refs) <= {row["memory_id"] for row in sources}:
        raise PromptValidationError("引用不在本次可用源记忆中")
    if len(set(refs)) < minimum:
        raise PromptValidationError("不同支撑源数量未达门槛")


def _records(value):
    """要求输入包含至少一条记录。"""
    if type(value) is not list or not value:
        raise PromptValidationError("记录列表不能为空")
    return value


def _compact_text(value: Any) -> str:
    """压缩多余行尾空格与连续空行，保留有效换行和缩进。"""
    if value is None:
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip("\n")


def _empty(language: str) -> str:
    return "(none)" if language == "en" else "（无）"


def _section(title: str, body: str) -> str:
    return f"### {title}\n{body}"


def _labeled_field(label: str, value: str, language: str) -> str:
    compact = _compact_text(value) or _empty(language)
    if language == "en":
        return f"{label}:\n{compact}" if "\n" in compact else f"{label}: {compact}"
    return f"{label}：\n{compact}" if "\n" in compact else f"{label}：{compact}"


def _format_memory_item(item: Mapping[str, Any], language: str, *, default_id: str | None = None) -> str:
    """把单条记忆记录压缩为紧凑元数据头 + 正文/条件/明细行块。"""
    parts: list[str] = []
    memory_id = item.get("memory_id") or default_id
    if memory_id:
        parts.append(str(memory_id))
    if item.get("layer"):
        parts.append(f"layer={item['layer']}")
    if item.get("type"):
        parts.append(f"type={item['type']}")
    if item.get("created_at"):
        parts.append(f"created_at={item['created_at']}")
    if item.get("access_count") is not None:
        parts.append(f"access_count={item['access_count']}")
    if item.get("score") is not None:
        parts.append(f"score={float(item['score']):.2f}")
    refs = item.get("from_refs")
    if isinstance(refs, Sequence) and not isinstance(refs, str) and refs:
        parts.append(f"from_refs={','.join(str(ref) for ref in refs)}")

    lines: list[str] = []
    if parts:
        lines.append("[" + " | ".join(parts) + "]")
    content_label = "Content" if language == "en" else "正文"
    cond_label = "Conditions" if language == "en" else "适用条件"
    details_label = "Details" if language == "en" else "原文明细"

    if "content" in item and item["content"] is not None:
        lines.append(_labeled_field(content_label, item["content"], language))
    if item.get("conditions"):
        lines.append(_labeled_field(cond_label, item["conditions"], language))
    if item.get("details"):
        lines.append(_labeled_field(details_label, item["details"], language))
    return "\n".join(lines) if lines else _empty(language)


def _format_name_list(names: Any, language: str) -> str:
    if not isinstance(names, Sequence) or isinstance(names, str) or not names:
        return _empty(language)
    sep = ", " if language == "en" else "、"
    return sep.join(str(name) for name in names)


def _format_fallback(payload: Mapping[str, Any], language: str) -> str:
    """对部分字段或测试占位输入进行无损紧凑文本格式化。"""
    if not payload:
        return _empty(language)
    blocks: list[str] = []
    for key, value in payload.items():
        if value is None or value == "" or value == []:
            rendered = _empty(language)
        elif isinstance(value, str):
            rendered = _compact_text(value) or _empty(language)
        elif isinstance(value, Mapping):
            rendered = (
                _format_memory_item(value, language)
                if "content" in value
                else json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            )
        elif isinstance(value, Sequence):
            rendered = "\n\n".join(
                _format_memory_item(row, language) if isinstance(row, Mapping) and "content" in row else str(row)
                for row in value
            )
        else:
            rendered = str(value)
        blocks.append(_section(str(key), rendered))
    return "\n\n".join(blocks)


def format_catalog_tree(domains, language):
    lines = []
    is_en = language == "en"
    sep = ": " if is_en else "："
    domain_prefix = "Domain" if is_en else "领域"
    topic_prefix = "Topic" if is_en else "主题"
    for domain in domains:
        profile = " [profile]" if domain["is_profile"] else ""
        lines.append(f"- {domain_prefix}[{domain['domain_id']}]{profile} {domain['name']}{sep}{domain['summary']}")
        for topic in domain["topics"]:
            lines.append(f"  - {topic_prefix}[{topic['topic_id']}] {topic['name']}{sep}{topic['summary']}")
    return "\n".join(lines) or _empty(language)


_CATALOG_SEP_CHARS = frozenset("-_/·、，,.:：'\"`()（）[]【】;；")
_FIXED_PROFILE_DOMAIN_NAMES = frozenset(("用户画像", "User Profile"))


def normalize_catalog_name(name: str) -> str:
    """比较目录名称时做 NFKC 归一化、忽略拉丁大小写、将 & 等价为 and 并忽略空白与常见分隔符。"""
    text = unicodedata.normalize("NFKC", name).replace("&", " and ")
    parts = [
        char.casefold() if "LATIN" in unicodedata.name(char, "") else char
        for char in text
        if not char.isspace() and char not in _CATALOG_SEP_CHARS
    ]
    if parts:
        return "".join(parts)
    return "".join(
        char.casefold() if "LATIN" in unicodedata.name(char, "") else char for char in text if not char.isspace()
    )


class PartialCatalogPlan(PromptValidationError):
    """保留已通过校验的归属分组，调用方单独处理未能唯一分配的条目。"""

    def __init__(self, valid, *, unknown_ids=False):
        super().__init__("目录分配有缺漏、重复或无效项")
        self.valid = valid
        self.unknown_ids = unknown_ids


def _is_ignorable_empty_catalog_group(row: Any) -> bool:
    """判断目录归属分组是否为字段合法但 `memory_ids: []` 为空的冗余占位分组。"""
    return (
        type(row) is dict
        and {"topic", "memory_ids"} <= row.keys()
        and not (row.keys() - {"domain", "topic", "memory_ids"})
        and type(row.get("memory_ids")) is list
        and len(row["memory_ids"]) == 0
    )


def _catalog_counts(rows: list, items: dict[str, bool]) -> tuple[dict[str, int], bool]:
    """全批统计，避免同一记忆被多个分组重复认领。"""
    counts: dict[str, int] = {}
    unknown_ids = False
    ignored_empty_group = False
    for row in rows:
        if _is_ignorable_empty_catalog_group(row):
            ignored_empty_group = True
            continue
        if type(row) is not dict:
            unknown_ids = True
            continue
        raw_ids = row.get("memory_ids")
        if type(raw_ids) is not list or not raw_ids:
            unknown_ids = True
            continue
        for mid in raw_ids:
            if type(mid) is not str or mid not in items:
                unknown_ids = True
            else:
                counts[mid] = counts.get(mid, 0) + 1
    if ignored_empty_group:
        record_output_fallback("ignore_empty_catalog_group")
    return counts, unknown_ids


def _catalog_target(row, is_profile: bool, payload, config: AlgorithmConfig) -> tuple[str, str]:
    """校验目标领域与主题对应的池，兼容已有句柄及归一化名称。"""
    catalog = payload["existing_catalog"]
    pool = payload.get("pool")
    if pool and (pool == "profile") != is_profile:
        raise PromptValidationError("记忆类型与规划池不匹配")
    topic = _soft_string(row["topic"], config.catalog_name_max_chars, config, short=True, field_name="catalog.topic")
    for domain in catalog:
        if domain["is_profile"] != is_profile and any(t["topic_id"] == topic for t in domain["topics"]):
            raise PromptValidationError("主题句柄与分池不匹配")

    if _is_empty_optional(row.get("domain")):
        if is_profile:
            return config.profile_domain_name, topic
        raise PromptValidationError("普通记忆须指定领域")
    name = _soft_string(row["domain"], config.catalog_name_max_chars, config, short=True, field_name="catalog.domain")
    handles = {d["domain_id"]: d["is_profile"] for d in catalog}
    profile_names = {normalize_catalog_name(n) for n in _FIXED_PROFILE_DOMAIN_NAMES}
    profile_names.update(normalize_catalog_name(d["name"]) for d in catalog if d["is_profile"])
    if handles.get(name, normalize_catalog_name(name) in profile_names) != is_profile:
        raise PromptValidationError("目标领域与记忆分池不匹配")
    return (config.profile_domain_name if is_profile else name), topic


def validate_catalog_plan(value, *, payload, config: AlgorithmConfig):
    """保留唯一且合法的分配结果；存在遗漏或越界引用时将合法项随异常传出。"""
    _object(value, ("assignments",))
    rows = value["assignments"]
    if type(rows) is not list:
        raise PromptValidationError("assignments 必须是 JSON 数组")
    items = {r["memory_id"]: r["type"] == "user_profile" for r in payload["new_memories"]}
    counts, unknown_ids = _catalog_counts(rows, items)

    # 第二遍逐组校验字段、名称上限与画像隔离，保留合法且唯一分配的条目。
    valid = []
    assigned_ids: set[str] = set()
    for row in rows:
        if type(row) is not dict or _is_ignorable_empty_catalog_group(row):
            continue
        try:
            _object(row, ("topic", "memory_ids"), ("domain",))
            raw_ids = row["memory_ids"]
            if type(raw_ids) is not list or not raw_ids:
                raise PromptValidationError("memory_ids 必须是非空数组")
            known_profiles = {items[mid] for mid in raw_ids if type(mid) is str and mid in items}
            if len(known_profiles) != 1:
                raise PromptValidationError("分组不能混合画像与普通记忆")
            resolved_domain, topic_text = _catalog_target(row, next(iter(known_profiles)), payload, config)

            kept = [mid for mid in raw_ids if type(mid) is str and mid in items and counts.get(mid) == 1]
            if not kept:
                continue
            valid.append(
                {
                    "domain": resolved_domain,
                    "topic": topic_text,
                    "memory_ids": kept,
                }
            )
            assigned_ids.update(kept)
        except PromptValidationError:
            continue

    if unknown_ids or len(assigned_ids) != len(items):
        raise PartialCatalogPlan(valid, unknown_ids=unknown_ids)
    return {"assignments": valid}


def _wrap_example_io(body: str, language: str) -> str:
    """将结构化输入正文包装成与 Prompt 样例一致的 输入/输出 围栏格式。"""
    longest = max(
        (len(match.group(0)) for match in _BACKTICK_RUN.finditer(body)),
        default=0,
    )
    fence = "`" * max(3, longest + 1)
    if language == "en":
        return f"Input:\n{fence}text\n{body}\n{fence}\n\nOutput:"
    return f"输入：\n{fence}text\n{body}\n{fence}\n\n输出："


def format_user_input(
    prompt_name: str,
    payload: Mapping[str, Any] | str,
    language: str = "zh",
) -> str:
    """将各记忆步骤的业务输入压缩整合为结构化紧凑文本，并对齐 Prompt 样例的输入/输出样式。"""
    if language not in _HEADINGS:
        raise ValueError(f"不支持的提示词语言 {language}")
    body = _format_user_input_body(prompt_name, payload, language)
    return _wrap_example_io(body, language)


def _format_user_input_body(
    prompt_name: str,
    payload: Mapping[str, Any] | str,
    language: str,
) -> str:
    """按任务类型拼装紧凑输入正文，不含外层样例输入/输出围栏。"""
    if isinstance(payload, str):
        return _compact_text(payload) or _empty(language)
    if not isinstance(payload, Mapping):
        raise TypeError("提示词输入须为映射或字符串")

    if prompt_name == "extract_session_memories" and any(
        key in payload for key in ("session_date", "history", "new_messages")
    ):
        return _render_extract_session_memories(payload, language)
    if prompt_name == "extract_write_memories" and any(key in payload for key in ("write_date", "content")):
        return _render_extract_write_memories(payload, language)
    if prompt_name == "memory_resolve" and ("candidate" in payload or "matches" in payload):
        return _render_memory_resolve(payload, language)
    if prompt_name == "source_memory_merge" and "items" in payload:
        return _render_source_memory_merge(payload, language)
    if prompt_name == "derive_memory_merge" and ("items" in payload or "sources" in payload):
        return _render_derive_memory_merge(payload, language)
    if prompt_name == "extract_behavior_pattern" and isinstance(payload.get("source"), Mapping):
        return _render_extract_behavior_pattern(payload, language)
    if prompt_name == "dream_derive" and "sources" in payload:
        return _render_dream_derive(payload, language)
    if prompt_name == "dream_review" and ("derived" in payload or "eligible_sources" in payload):
        return _render_dream_review(payload, language)
    if prompt_name == "dream_review_rewrite" and ("derived" in payload or "selected_sources" in payload):
        return _render_dream_review_rewrite(payload, language)
    if prompt_name == "catalog_update_plan" and "existing_catalog" in payload:
        return _render_catalog_update_plan(payload, language)
    if prompt_name == "catalog_update_topic" and "entries" in payload:
        return _render_catalog_update_topic(payload, language)
    if prompt_name == "catalog_update_domain" and "topics" in payload:
        return _render_catalog_update_domain(payload, language)
    if prompt_name == "catalog_split_topic" and "samples" in payload:
        return _render_catalog_split_topic(payload, language)
    return _format_fallback(payload, language)


def _render_extract_session_memories(payload: Mapping[str, Any], language: str) -> str:
    """渲染 extract_session_memories 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    session_date = _compact_text(payload.get("session_date")) or empty
    history = _compact_text(payload.get("history")) or empty
    new_messages = _compact_text(payload.get("new_messages")) or empty
    return "\n\n".join(
        (
            _section("Session Date" if is_en else "会话日期", session_date),
            _section(
                "History (context and reference resolution only; do not re-extract)"
                if is_en
                else "历史消息（仅作上下文与指代消解，不要重复抽取）",
                history,
            ),
            _section(
                "New Messages (extract new information or explicit corrections only from here)"
                if is_en
                else "本批新增消息（仅从中抽取新增信息或明确修正）",
                new_messages,
            ),
        )
    )


def _render_extract_write_memories(payload: Mapping[str, Any], language: str) -> str:
    """渲染 extract_write_memories 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    write_date = _compact_text(payload.get("write_date")) or empty
    content = _compact_text(payload.get("content")) or empty
    return "\n\n".join(
        (
            _section("Write Date" if is_en else "写入日期", write_date),
            _section("Text to Write" if is_en else "待写入文本", content),
        )
    )


def _render_memory_resolve(payload: Mapping[str, Any], language: str) -> str:
    """渲染 memory_resolve 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    layer = _compact_text(payload.get("layer")) or empty
    candidate = payload.get("candidate")
    candidate_text = (
        _format_memory_item(candidate, language, default_id="candidate")
        if isinstance(candidate, Mapping)
        else (_compact_text(candidate) or empty)
    )
    matches = payload.get("matches") or []
    matches_text = "\n\n".join(_format_memory_item(row, language) for row in matches) if matches else empty
    return "\n\n".join(
        (
            _section("Memory Layer" if is_en else "记忆层级", layer),
            _section("Candidate Memory" if is_en else "待判定候选记忆", candidate_text),
            _section(
                "Retrieved Existing Memories (in retrieval order)" if is_en else "召回的已有记忆（按召回顺序）",
                matches_text,
            ),
        )
    )


def _render_source_memory_merge(payload: Mapping[str, Any], language: str) -> str:
    """渲染 source_memory_merge 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    target_type = _compact_text(payload.get("target_type")) or empty
    items = payload.get("items") or []
    items_text = "\n\n".join(_format_memory_item(row, language) for row in items) if items else empty
    return "\n\n".join(
        (
            _section("Target Memory Type" if is_en else "目标记忆类型", target_type),
            _section("Memories to Merge" if is_en else "待合并记忆列表", items_text),
        )
    )


def _render_derive_memory_merge(payload: Mapping[str, Any], language: str) -> str:
    """渲染 derive_memory_merge 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    target_type = _compact_text(payload.get("target_type")) or empty
    derive_mode = _compact_text(payload.get("derive_mode")) or empty
    items = payload.get("items") or []
    items_text = "\n\n".join(_format_memory_item(row, language) for row in items) if items else empty
    sources = payload.get("sources") or []
    sources_text = "\n\n".join(_format_memory_item(row, language) for row in sources) if sources else empty
    return "\n\n".join(
        (
            _section("Target Memory Type" if is_en else "目标记忆类型", target_type),
            _section("Derive Mode" if is_en else "派生模式", derive_mode),
            _section(
                "Derived Memories to Merge" if is_en else "待合并派生记忆列表",
                items_text,
            ),
            _section(
                "Candidate Supporting Source Memories" if is_en else "候选支撑源记忆列表",
                sources_text,
            ),
        )
    )


def _render_extract_behavior_pattern(payload: Mapping[str, Any], language: str) -> str:
    """渲染 extract_behavior_pattern 的用户消息正文。"""
    is_en = language == "en"
    return _section(
        "Source Memory" if is_en else "源记忆",
        _format_memory_item(payload["source"], language),
    )


def _render_dream_derive(payload: Mapping[str, Any], language: str) -> str:
    """渲染 dream_derive 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    derive_mode = _compact_text(payload.get("derive_mode")) or empty
    raw_types = payload.get("target_types")
    if raw_types is None and payload.get("target_type"):
        raw_types = [payload["target_type"]]
    target_types_text = _format_name_list(raw_types, language)
    sources = payload.get("sources") or []
    sources_text = "\n\n".join(_format_memory_item(row, language) for row in sources) if sources else empty
    return "\n\n".join(
        (
            _section("Derive Mode" if is_en else "派生模式", derive_mode),
            _section(
                "Target Memory Types" if is_en else "允许的目标记忆类型",
                target_types_text,
            ),
            _section(
                "Candidate Source Memories" if is_en else "候选源记忆列表",
                sources_text,
            ),
        )
    )


def _render_dream_review(payload: Mapping[str, Any], language: str) -> str:
    """渲染 dream_review 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    derive_mode = _compact_text(payload.get("derive_mode")) or empty
    derived = payload.get("derived")
    derived_text = (
        _format_memory_item(derived, language) if isinstance(derived, Mapping) else (_compact_text(derived) or empty)
    )
    sources = payload.get("eligible_sources") or []
    sources_text = "\n\n".join(_format_memory_item(row, language) for row in sources) if sources else empty
    return "\n\n".join(
        (
            _section("Derive Mode" if is_en else "派生模式", derive_mode),
            _section(
                "Derived Memory Under Review" if is_en else "待复核派生记忆",
                derived_text,
            ),
            _section(
                "Current Eligible Source Memories" if is_en else "当前可见有效支撑源",
                sources_text,
            ),
        )
    )


def _render_dream_review_rewrite(payload: Mapping[str, Any], language: str) -> str:
    """渲染 dream_review_rewrite 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    derived = payload.get("derived")
    derived_text = (
        _format_memory_item(derived, language) if isinstance(derived, Mapping) else (_compact_text(derived) or empty)
    )
    reason = _compact_text(payload.get("reason")) or empty
    sources = payload.get("selected_sources") or []
    sources_text = "\n\n".join(_format_memory_item(row, language) for row in sources) if sources else empty
    return "\n\n".join(
        (
            _section("Original Derived Memory" if is_en else "原派生记忆", derived_text),
            _section("Review Revision Rationale" if is_en else "复核修订依据", reason),
            _section(
                "Selected Source Memories" if is_en else "已选定支撑源",
                sources_text,
            ),
        )
    )


def _render_catalog_update_plan(payload: Mapping[str, Any], language: str) -> str:
    """渲染 catalog_update_plan 的用户消息正文。"""
    is_en = language == "en"
    _object(payload, ("existing_catalog", "new_memories"), ("pool",))
    tree = payload["existing_catalog"]
    if type(tree) is not list:
        raise PromptValidationError("existing_catalog 必须为列表")
    entries = _records(payload["new_memories"])
    pool = payload.get("pool")
    sections = []
    if pool == "profile":
        sections.append(
            _section(
                "Planning Pool" if is_en else "规划池",
                (
                    "profile (user_profile memories only: all items belong to the fixed "
                    "[profile] domain; output domain as the fixed profile domain name "
                    "and reuse or create topic names under it)"
                )
                if is_en
                else (
                    "profile（画像池：仅含 user_profile，全部归入固定的 [profile] 用户画像领域，"
                    "domain 固定填写「用户画像」，复用或新建该领域下的主题名称）"
                ),
            )
        )
    elif pool == "ordinary":
        sections.append(
            _section(
                "Planning Pool" if is_en else "规划池",
                (
                    "ordinary (fact/experience only: assign every memory to an existing "
                    "or new ordinary domain name and topic name; never target [profile])"
                )
                if is_en
                else (
                    "ordinary（普通池：仅含 fact/experience，为每条记忆指定已有或新建的"
                    "普通领域名称与主题名称，禁止归入 [profile] 画像领域）"
                ),
            )
        )
    sections.extend(
        (
            _section(
                "Catalog State" if is_en else "现有目录状态",
                "existing" if tree else "empty",
            ),
            _section(
                "Existing Catalog Tree" if is_en else "现有目录树",
                format_catalog_tree(tree, language),
            ),
            _section(
                "New Memories to Assign" if is_en else "待归类新记忆",
                "\n\n".join(_format_memory_item(row, language) for row in entries),
            ),
        )
    )
    return "\n\n".join(sections)


def _render_catalog_update_topic(payload: Mapping[str, Any], language: str) -> str:
    """渲染 catalog_update_topic 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    name = _compact_text(payload.get("name")) or empty
    prev_summary = _compact_text(payload.get("previous_summary")) or empty
    entries = payload.get("entries") or []
    entries_text = "\n\n".join(_format_memory_item(row, language) for row in entries) if entries else empty
    return "\n\n".join(
        (
            _section("Topic Name" if is_en else "主题名称", name),
            _section("Previous Summary" if is_en else "当前主题摘要", prev_summary),
            _section(
                "Current Topic Entries" if is_en else "当前主题成员记忆",
                entries_text,
            ),
        )
    )


def _render_catalog_update_domain(payload: Mapping[str, Any], language: str) -> str:
    """渲染 catalog_update_domain 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    name = _compact_text(payload.get("name")) or empty
    prev_summary = _compact_text(payload.get("previous_summary")) or empty
    topics = payload.get("topics") or []
    if topics:
        sep = ": " if is_en else "："
        topic_prefix = "Topic" if is_en else "主题"
        topics_text = "\n".join(
            f"- {topic_prefix}[{row.get('topic_id', '')}] {_compact_text(row.get('name'))}{sep}{_compact_text(row.get('summary'))}"
            for row in topics
        )
    else:
        topics_text = empty
    return "\n\n".join(
        (
            _section("Domain Name" if is_en else "领域名称", name),
            _section("Previous Summary" if is_en else "当前领域摘要", prev_summary),
            _section(
                "Current Domain Topics" if is_en else "当前领域包含的子主题",
                topics_text,
            ),
        )
    )


def _render_catalog_split_topic(payload: Mapping[str, Any], language: str) -> str:
    """渲染 catalog_split_topic 的用户消息正文。"""
    empty = _empty(language)
    is_en = language == "en"
    domain_name = _compact_text(payload.get("domain_name")) or empty
    is_profile = bool(payload.get("is_profile"))
    profile_flag = "true" if is_profile else "false"
    domain_text = (
        f"{domain_name} (is_profile={profile_flag})" if is_en else f"{domain_name}（is_profile={profile_flag}）"
    )
    topic_name = _compact_text(payload.get("topic_name")) or empty
    topic_summary = _compact_text(payload.get("topic_summary")) or empty
    total_count = payload.get("total_count")
    count_suffix = ""
    if isinstance(total_count, int) and total_count >= 0:
        count_suffix = f" ({total_count} items)" if is_en else f"（当前 {total_count} 条）"
    topic_info = "\n".join(
        (
            (f"Name: {topic_name}{count_suffix}" if is_en else f"名称：{topic_name}{count_suffix}"),
            (f"Summary: {topic_summary}" if is_en else f"摘要：{topic_summary}"),
        )
    )
    siblings_text = _format_name_list(payload.get("sibling_names"), language)
    samples = payload.get("samples") or []
    samples_text = "\n\n".join(_format_memory_item(row, language) for row in samples) if samples else empty
    return "\n\n".join(
        (
            _section("Parent Domain" if is_en else "所属领域", domain_text),
            _section("Original Topic" if is_en else "原主题信息", topic_info),
            _section(
                "Existing Sibling Topics" if is_en else "同域已有其他主题",
                siblings_text,
            ),
            _section(
                "Representative Memory Samples" if is_en else "代表记忆样本",
                samples_text,
            ),
        )
    )


def _resolve_prompt_dir(language: str, prompt_dir: Path | None):
    if language not in _HEADINGS:
        raise ValueError(f"不支持的提示词语言 {language}")
    if prompt_dir is None:
        return resources.files(__package__).joinpath("prompts", language)
    # 可传双语资产根目录，也可直接传单一语言的自定义模板目录。
    root = Path(prompt_dir)
    return root / language if (root / language).is_dir() else root


def _template(name: str, language: str, prompt_dir: Path | None = None) -> dict:
    """核对模板身份和章节。默认直接读取当前已安装 SDK 的 YAML。"""
    if name not in PROMPT_NAMES:
        raise ValueError(f"未知提示词 {name}")
    directory = _resolve_prompt_dir(language, prompt_dir)
    document = yaml.safe_load(directory.joinpath(f"{name}.yaml").read_text(encoding="utf-8"))
    _object(document, ("purpose", language))
    if document["purpose"] != name:
        raise ValueError(f"模板标识不匹配 {name}")
    template = _string(document[language])
    if tuple(re.findall(r"^## .*?$", template, re.M)) != _HEADINGS[language]:
        raise ValueError(f"模板 {name} 的 {language} 章节无效")
    return document


def memory_type_specs(language: str = "zh", *, prompt_dir: Path | None = None) -> dict[str, str]:
    """从独立的 memory_types.yaml 加载各记忆类型的通用定义、边界与落盘格式规范。"""
    directory = _resolve_prompt_dir(language, prompt_dir)
    document = yaml.safe_load(directory.joinpath(f"{MEMORY_TYPES_NAME}.yaml").read_text(encoding="utf-8"))
    _object(document, ("purpose", "content_formats"))
    if document["purpose"] != MEMORY_TYPES_NAME:
        raise ValueError(f"模板标识不匹配 {MEMORY_TYPES_NAME}")
    formats = _object(document["content_formats"], _CONTENT_FORMAT_KEYS)
    return {key: _string(formats[key]) for key in _CONTENT_FORMAT_KEYS}


def _validate_content_format_overrides(overrides: Mapping[str, str] | None) -> None:
    unknown = set(overrides or ()) - set(_CONTENT_FORMAT_KEYS)
    if unknown:
        raise ValueError(f"未知记忆类型规范覆盖项: {sorted(unknown)}")


def _format_instructions(
    formats: Mapping[str, str],
    content_types: Sequence[str],
    *,
    overrides: Mapping[str, str] | None = None,
) -> str:
    """按本次调用允许的类型分段拼出记忆类型定义、适用边界与字段格式规范，支持按类型覆盖。"""
    merged = {**formats, **(overrides or {})}
    _object(merged, _CONTENT_FORMAT_KEYS)
    return "\n\n".join(_string(merged[key]) for key in ("common", *content_types))


def prompt_asset_snapshot(
    language: str = "zh",
    *,
    prompt_dir: Path | None = None,
    content_format_overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """返回十三份模板的可重放文本，保留配置占位符，展开独立的共享记忆类型规范。"""
    _validate_content_format_overrides(content_format_overrides)
    formats = memory_type_specs(language, prompt_dir=prompt_dir)
    all_formats = _format_instructions(
        formats,
        ("user_profile", "fact", "experience"),
        overrides=content_format_overrides,
    )
    return {
        name: _template(name, language, prompt_dir)[language].replace("{memory_content_format}", all_formats)
        for name in PROMPT_NAMES
    }


def render_messages(
    prompt_name: str,
    payload: Mapping[str, Any] | str,
    config: AlgorithmConfig,
    *,
    content_types: Sequence[str] = (),
    content_format_overrides: Mapping[str, str] | None = None,
    max_payload_bytes: int | None = None,
    prompt_dir: Path | None = None,
) -> list[dict[str, str]]:
    """渲染指定记忆任务的 [system, user] 两条消息并校验预算。

    Args:
        prompt_name: 任务模板名（PROMPT_NAMES 之一），对应 prompts/<lang>/<name>.yaml。
        payload: 业务输入字典或纯文本，由 format_user_input 压缩为结构化紧凑文本放入 user 消息。
        config: AlgorithmConfig，提供 prompt_language 与各类 *_max_chars 数值占位符。
        content_types: 本步骤允许产出的记忆类型序列；非空时从 memory_types.yaml 展开 {memory_content_format}。
        content_format_overrides: 可选的按类型文案覆盖表（键限于 common/user_profile/fact/experience）。
        max_payload_bytes: 可选的 user 消息 UTF-8 字节上限，超限时直接抛出 ValueError。
        prompt_dir: 可选的自定义模板目录，默认读取包内内置的 prompts 目录。
    """
    # 步骤 1：按调用方指定的类型分段填入记忆类型规范，确保生成正文的步骤具备类型边界与字段约束。
    _validate_content_format_overrides(content_format_overrides)
    language = config.prompt_language
    document = _template(prompt_name, language, prompt_dir)
    template = document[language]
    if template.count("{memory_content_format}") != int(bool(content_types)):
        raise ValueError(f"记忆类型占位符不匹配： {prompt_name}")
    if content_types:
        formats = memory_type_specs(language, prompt_dir=prompt_dir)
        template = template.replace(
            "{memory_content_format}",
            _format_instructions(formats, content_types, overrides=content_format_overrides),
        )

    # 步骤 2：数值占位符只取允许的配置上限，模型输入无法更改系统指令。
    for placeholder in set(_PLACEHOLDER.findall(template)):
        if placeholder not in _LIMITS:
            raise ValueError(f"未知提示词占位符 {placeholder}")
        limit = getattr(config, placeholder)
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"提示词长度上限无效 {placeholder}")
        template = template.replace("{" + placeholder + "}", str(limit))

    # 步骤 3：按最终发送的 user 消息计量 UTF-8 字节。
    rendered_user = format_user_input(prompt_name, payload, language)
    if max_payload_bytes is not None and utf8_bytes(rendered_user) > max_payload_bytes:
        raise ValueError("提示词输入超出字节预算")
    return [
        {"role": "system", "content": template},
        {"role": "user", "content": rendered_user},
    ]


def invoke(
    llm: LLMInvoker,
    prompt_name: str,
    payload: Mapping[str, Any] | str,
    config: AlgorithmConfig,
    *,
    validator: Callable[[Any], Any],
    hooks: RuntimeHooks | None = None,
    content_types: Sequence[str] = (),
    content_format_overrides: Mapping[str, str] | None = None,
    max_payload_bytes: int | None = None,
    prompt_dir: Path | None = None,
) -> Any:
    """使用同一请求重试，业务校验器只接收经 JSON 和容器修复后的结果。"""
    messages = render_messages(
        prompt_name,
        payload,
        config,
        content_types=content_types,
        content_format_overrides=content_format_overrides,
        max_payload_bytes=max_payload_bytes,
        prompt_dir=prompt_dir,
    )

    request = LLMRequest(prompt_name, messages[0]["content"], messages[1]["content"])
    return invoke_validated(llm, request, config, validator, hooks)
