"""按 UTF-8 字节预算渲染常驻目录文本。"""

import heapq
import re
from collections.abc import Iterator, Sequence
from typing import Literal

from ..byte_budget import result_budget, utf8_bytes
from ..catalog_models import CatalogSnapshot
from ..config import AlgorithmConfig

_Prefix = Literal["d", "t", "m"]
_SENTENCE_END = re.compile(r"""(?:[。！？!?]+|\.+(?=[\s"'”’]|$))["'”’」』]*""")


class ToolHandleMap:
    """调用方持有的会话内短句柄映射，可供后续目录浏览和记忆读取复用。"""

    def __init__(self) -> None:
        self._handles: dict[tuple[str, str], str] = {}
        self._ids: dict[str, tuple[str, str]] = {}
        self._counts = {"d": 0, "t": 0, "m": 0}

    def alias(self, prefix: _Prefix, real_id: str) -> str:
        """为同层同一标识复用稳定的短句柄。"""
        if prefix not in self._counts:
            raise ValueError("不支持的短句柄前缀")
        key = (prefix, real_id)
        if key not in self._handles:
            self._counts[prefix] += 1
            handle = f"{prefix}{self._counts[prefix]}"
            self._handles[key] = handle
            self._ids[handle] = key
        return self._handles[key]

    def resolve(self, value: str, expected_prefix: _Prefix) -> str:
        """还原真实标识，对层级错误的句柄明确报错。"""
        if value in self._ids:
            prefix, real_id = self._ids[value]
        elif len(value) >= 2 and value[0] in self._counts and value[1:].isdigit():
            prefix, real_id = value[0], value
        else:
            return value
        if prefix != expected_prefix:
            raise ValueError(f"需要 {expected_prefix} 层级的短句柄，收到 {value!r}")
        return real_id

    def resolve_many(self, values: Sequence[str], expected_prefix: _Prefix) -> list[str]:
        """按原始顺序批量还原同层句柄。"""
        return [self.resolve(value, expected_prefix) for value in values]


def _headings(
    snapshot: CatalogSnapshot,
    config: AlgorithmConfig,
    ranked_domain_ids: Sequence[str] | None,
    handle_map: ToolHandleMap | None,
) -> tuple[list[str], dict[int, str], dict[int, str]]:
    """生成两级标题骨架，按行号记录各级摘要。"""
    domains = {
        d.domain_id: (config.profile_domain_name if d.is_profile else d.name, d.summary, d.topic_ids)
        for d in snapshot.domains
    }
    topics = {t.topic_id: (t.name, t.summary) for t in snapshot.topics}
    if snapshot.unassigned_ids:
        # 快照只有未归类标识，没有记忆类型；展示一个虚拟入口，不推断画像归属。
        name = config.text("未归类", "Uncategorized")
        virtual = "@unassigned/general"
        domains[f"{virtual}/domain"] = (name, "", [virtual])
        topics[virtual] = (name, "")
    ranks = {did: idx for idx, did in enumerate(ranked_domain_ids or ())}
    headings = []
    domain_summaries = {}
    topic_summaries = {}
    for did in sorted(domains, key=lambda key: (ranks.get(key, len(ranked_domain_ids or ())), key)):
        name, summary, topic_ids = domains[did]
        domain_summaries[len(headings)] = summary
        display_id = handle_map.alias("d", did) if handle_map is not None else did
        headings.append(f"{name} ({display_id})")
        for tid in sorted(topic_ids):
            title, description = topics[tid]
            topic_summaries[len(headings)] = description
            display_id = handle_map.alias("t", tid) if handle_map is not None else tid
            headings.append(f"  {title} ({display_id})")
    return headings, domain_summaries, topic_summaries


def _add_summaries(headings: list[str], summaries: dict[int, str]) -> list[str]:
    """只为非空摘要添加前置空格。"""
    lines = headings.copy()
    for index, summary in summaries.items():
        if summary:
            lines[index] += " " + summary
    return lines


def _summary_options(text: str, limit: int, sentence_suffix: str) -> Iterator[tuple[int, int, str]]:
    """按字节数递增枚举摘要前缀，首句可完整展示后只在句末截断。"""
    if not text:
        return
    full_size = 1 + utf8_bytes(text)
    ends = (match.end() for match in _SENTENCE_END.finditer(text))
    next_end = next(ends, None)
    first_size = full_size if next_end is None else 1 + utf8_bytes(text[:next_end]) + len(sentence_suffix)
    has_sentence = False
    size = 1
    for end, char in enumerate(text, 1):
        size += utf8_bytes(char)
        if size >= full_size or size > limit:
            break
        if end == next_end:
            has_sentence = True
            next_end = next(ends, None)
            suffix = sentence_suffix
        elif not has_sentence and not char.isspace() and size + 3 < first_size:
            suffix = "..."
        else:
            continue
        option_size = size + len(suffix)
        if option_size < full_size and option_size <= limit:
            yield option_size, end, suffix
    if full_size <= limit:
        yield full_size, len(text), ""


def _render_with_hint(
    headings: list[str], summaries: dict[int, str], hint: str, budget: int, sentence_suffix: str
) -> str | None:
    """先为每个节点分配首个可展示前缀，再优先扩展最短摘要。"""
    base = "\n".join([*headings, hint])
    remaining = budget - utf8_bytes(base)
    if remaining < 0:
        return None
    if not remaining:
        return base
    if sum(1 + utf8_bytes(text) for text in summaries.values() if text) <= remaining:
        return "\n".join([*_add_summaries(headings, summaries), hint])
    choices = []
    for index, text in summaries.items():
        options = _summary_options(text, remaining, sentence_suffix)
        first = next(options, None)
        if first:
            size, end, suffix = first
            choices.append((False, size, index, end, suffix, options))
    heapq.heapify(choices)
    sizes = {}
    prefixes = {}
    while choices and remaining:
        _, size, index, end, suffix, options = heapq.heappop(choices)
        growth = size - sizes.get(index, 0)
        if growth > remaining:
            continue
        remaining -= growth
        sizes[index] = size
        prefixes[index] = (end, suffix)
        following = next(options, None)
        if following:
            size, end, suffix = following
            heapq.heappush(choices, (True, size, index, end, suffix, options))
    fitted = {index: summaries[index][:end] + suffix for index, (end, suffix) in prefixes.items()}
    return "\n".join([*_add_summaries(headings, fitted), hint])


def render_catalog_summary(
    snapshot: CatalogSnapshot | None,
    config: AlgorithmConfig,
    *,
    ranked_domain_ids: Sequence[str] | None = None,
    max_bytes: int | None = None,
    handle_map: ToolHandleMap | None = None,
) -> str:
    """依次尝试完整目录、主题渐填、骨架渐填、领域渐填、仅领域名和浏览提示。"""
    if type(max_bytes) is int and max_bytes == 0:
        return ""
    budget = result_budget(max_bytes, config.catalog_max_bytes)
    if not budget or snapshot is None:
        return ""
    headings, domains, topics = _headings(snapshot, config, ranked_domain_ids, handle_map)
    descriptions = _add_summaries(headings, domains)
    complete = "\n".join(_add_summaries(descriptions, topics))
    if utf8_bytes(complete) <= budget:
        return complete

    hint = config.text("可调用 catalog_browse 展开目录。", "Call catalog_browse to expand the catalog.")
    domain_headings = [headings[index] for index in domains]
    for labels, flexible, suffix in (
        (descriptions, topics, ""),
        (headings, domains, "..."),
        (domain_headings, dict(enumerate(domains.values())), "..."),
    ):
        result = _render_with_hint(labels, flexible, hint, budget, suffix)
        if result is not None:
            return result
    domains_only = "\n".join(domain_headings)
    if utf8_bytes(domains_only) <= budget:
        return domains_only
    return hint if utf8_bytes(hint) <= budget else ""
