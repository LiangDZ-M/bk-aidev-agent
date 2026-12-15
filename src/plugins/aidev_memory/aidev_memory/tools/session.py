"""按完整用户轮次抽取会话记忆，分别保留模型视图和平台原始消息游标。"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import partial
from itertools import count
from typing import Literal, get_args

from pydantic import ConfigDict, Field, JsonValue, model_validator

from ..config import AlgorithmConfig
from ..models import TYPES, CoreModel, MemoryBody, MemoryCandidate, Text, _body
from ..output_fallbacks import record_output_fallback
from ..prompt_loader import PromptValidationError, _is_empty_optional, _object, _string, invoke
from ..runtime import LLMInvoker, RuntimeHooks

Trigger = Literal["turn_threshold", "char_threshold", "idle_timeout", "import_end", "manual"]
Redactor = Callable[[str], str] | None


class SessionToolCall(CoreModel):
    """助手发起的工具调用，兼容扁平参数与 function 封装。"""

    id: Text | None = None
    name: Text
    arguments: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def normalize_tool_call(cls, call):
        """解开调用外层结构，将 JSON 参数字符串转换为对象。"""
        if not isinstance(call, dict):
            return call
        if "function" in call:
            if call.keys() - {"id", "type", "function"} or call.get("type", "function") != "function":
                raise ValueError("工具调用外层结构无效")
            function = call["function"]
            if not isinstance(function, dict) or function.keys() - {"name", "arguments"}:
                raise ValueError("工具调用的 function 结构无效")
            call = {**function, "id": call.get("id")}
        if isinstance(call.get("arguments"), str):
            call = {**call, "arguments": json.loads(call["arguments"])}
        return call


class SessionMessage(CoreModel):
    """会话原始消息，工具调用与回执通过调用 ID 配对。"""

    model_config = ConfigDict(extra="ignore", from_attributes=True)
    message_id: Text | None = None
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_calls: list[SessionToolCall] = Field(default_factory=list)
    tool_call_id: Text | None = None
    tool_name: Text | None = None

    @model_validator(mode="after")
    def check_tool_roles(self) -> SessionMessage:
        """检查调用和回执字段归属的消息角色。"""
        if self.tool_calls and self.role != "assistant":
            raise ValueError("只有助手消息可以携带工具调用")
        if self.role != "tool" and (self.tool_name or self.tool_call_id):
            raise ValueError("只有工具回执可以指定工具名或调用 ID")
        return self


class SessionExtractResult(CoreModel):
    """全部批次成功后，按输入顺序返回候选、已消费前缀 ID 及未封批原文。"""

    candidates: list[MemoryCandidate]
    consumed_message_ids: list[str]
    remaining_messages: list[SessionMessage]


_CREDENTIAL_KEY = (
    r"(?:[\w.-]*[_-])?(?:api[_-]?key|secret(?:[_-]?(?:access[_-]?)?(?:key|token))?|"
    r"password|passwd|token|access[_-]?token|refresh[_-]?token|auth[_-]?token|private[_-]?key)"
)
_CREDENTIAL = re.compile(
    rf"""(?i)(\b{_CREDENTIAL_KEY}\b["']?\s*[:=]\s*)("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\[(?:已脱敏|redacted)\]|[^\s,;\]\}}]+)"""
)
_KEY = re.compile(_CREDENTIAL_KEY, re.IGNORECASE)
_AUTH = re.compile(r"(?i)\b((?:Bearer|Basic)\s+)[a-z0-9._~+/=-]+")
_PRIVATE_KEY = re.compile(r"-----BEGIN ([-\w ]*PRIVATE KEY)-----.*?-----END \1-----", re.S)
_ASSISTANT_MARKER = re.compile(r" \[\.\.\.\d+ chars omitted\.\.\.\] ")
_TOOL_MARKER = re.compile(r"\n\n\[\.\.\.\d+ bytes omitted by truncate\.\.\.\]\n\n")
DETAIL_SEPARATOR = "\n---\n"


def _redact(text: str, redact_text: Redactor, marker: str) -> str:
    """先调用平台脱敏函数，再遮盖私钥、认证头和凭据值。"""
    if redact_text is not None:
        text = redact_text(text)
        if type(text) is not str:
            raise TypeError("平台脱敏函数必须返回字符串")
    text = _PRIVATE_KEY.sub(marker, text)
    text = _AUTH.sub(r"\1" + marker, text)

    def hide_value(match: re.Match[str]) -> str:
        quote = match[2][:1] if match[2][0] in "\"'" else ""
        return f"{match[1]}{quote}{marker}{quote}"

    return _CREDENTIAL.sub(hide_value, text)


def _redact_values(value: JsonValue, redact_text: Redactor, marker: str) -> JsonValue:
    """递归清洗工具参数，凭据字段按键名整值遮盖。"""
    if isinstance(value, dict):
        return {
            key: marker if _KEY.fullmatch(key) else _redact_values(item, redact_text, marker)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_values(item, redact_text, marker) for item in value]
    if isinstance(value, str):
        return _redact(value, redact_text, marker)
    return value


def truncate_details(text: str, limit: int, language: str = "zh") -> str:
    """超出明细上限时保留前缀与当前语言的截断标记。"""
    if len(text) <= limit:
        return text
    marker = "...[truncated]" if language == "en" else "...[截断]"
    return text[: max(0, limit - len(marker))] + marker[:limit]


def _normalized(value: str) -> str:
    """折叠连续空白，仅用于比较。"""
    return " ".join(value.split())


def _details(parts: Sequence[str], config: AlgorithmConfig, *, deduplicate: bool) -> str | None:
    """按输入顺序拼接非空明细，按需去重后限制总字符数。"""
    seen = set()
    kept = []
    for part in parts:
        normalized = _normalized(part)
        if normalized and (not deduplicate or normalized not in seen):
            seen.add(normalized)
            kept.append(part)
    if not kept:
        return None
    return truncate_details(DETAIL_SEPARATOR.join(kept), config.fact_details_max_chars, config.prompt_language)


def _tool_view(text: str, config: AlgorithmConfig) -> str:
    """按 UTF-8 字节保留工具回执首尾，复用已合规的截断视图。"""
    raw = text.encode()
    if len(raw) <= config.tool_result_max_bytes:
        return text
    head_size, tail_size = config.tool_result_head_bytes, config.tool_result_tail_bytes
    for marker in _TOOL_MARKER.finditer(text):
        if len(text[: marker.start()].encode()) <= head_size and len(text[marker.end() :].encode()) <= tail_size:
            return text
    head = raw[:head_size].decode(errors="ignore")
    tail = raw[-tail_size:].decode(errors="ignore") if tail_size else ""
    omitted = len(raw) - len(head.encode()) - len(tail.encode())
    return f"{head}\n\n[...{omitted} bytes omitted by truncate...]\n\n{tail}"


def _assistant_view(text: str, config: AlgorithmConfig) -> str:
    """按字符保留助手回复首尾，避免重复截断。"""
    head, tail = config.assistant_head_chars, config.assistant_tail_chars
    if len(text) <= head + tail or _ASSISTANT_MARKER.fullmatch(text[head : len(text) - tail]):
        return text
    return f"{text[:head]} [...{len(text) - head - tail} chars omitted...] " + (text[-tail:] if tail else "")


def _render_assistant(
    text: str,
    calls: Sequence[SessionToolCall],
    blocked_tools: set[str],
    redact_text: Redactor,
    marker: str,
    config: AlgorithmConfig,
) -> str | None:
    """先过滤工具，再裁剪回复；纯隐藏工具调用不生成空助手消息。"""
    visible = []
    cap = config.tool_args_max_chars
    for call in calls:
        if call.name in blocked_tools:
            continue
        values = _redact_values(call.arguments, redact_text, marker)
        args = json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(args) > cap:
            args = args[: max(0, cap - 3)] + "..."[:cap]
        visible.append(f"{call.name}({args})")
    if calls and not visible and not text.strip():
        return None
    suffix = " [tools: " + "; ".join(visible) + "]" if visible else ""
    return _assistant_view(text, config) + suffix


@dataclass(frozen=True)
class _MessageView:
    """仅保留模型可见文本、原始位置和明细权限。"""

    index: int
    text: str
    allow_details: bool


@dataclass(frozen=True)
class _Batch:
    """同一批的全部重试共用固定历史和新增消息。"""

    history: str
    new_messages: str
    suppress_details: bool


def _message_ids(rows: Sequence[SessionMessage]) -> list[str]:
    """在历史和新增消息的共同命名空间中分配临时 ID，避开显式 ID。"""
    explicit = [row.message_id for row in rows if row.message_id is not None]
    used = set(explicit)
    if len(used) != len(explicit):
        raise ValueError("会话消息 ID 重复")
    free = (f"m{i}" for i in count(1) if f"m{i}" not in used)
    return [row.message_id or next(free) for row in rows]


def _render_turns(
    rows: Sequence[SessionMessage],
    ids: Sequence[str],
    history_size: int,
    config: AlgorithmConfig,
    hidden: set[str],
    blocked_tools: set[str],
    omit_details: set[str],
    redact_text: Redactor,
) -> tuple[list[list[_MessageView]], list[list[_MessageView]]]:
    """跨历史和新增消息配对调用与回执，分别按用户消息开轮。"""
    previous, turns = [], []
    tool_names, hidden_calls = {}, set()
    marker = config.text("[已脱敏]", "[redacted]")
    for index, (msg, mid) in enumerate(zip(rows, ids, strict=True)):
        for call in msg.tool_calls:
            if call.id:
                if call.id in tool_names:
                    raise ValueError("工具调用 ID 重复")
                tool_names[call.id] = call.name
                if mid in hidden or call.name in blocked_tools:
                    hidden_calls.add(call.id)
        if mid in hidden:
            continue
        role: str = msg.role
        if role == "tool":
            if msg.tool_call_id in hidden_calls:
                continue
            linked = tool_names.get(msg.tool_call_id)
            if linked and msg.tool_name and linked != msg.tool_name:
                raise ValueError("工具回执名称与调用不一致")
            name = msg.tool_name or linked
            if name in blocked_tools:
                continue
            role = f"tool({name or '?'})"

        text = _redact(msg.content, redact_text, marker)
        allow_details = mid not in omit_details and bool(text.strip())
        if msg.role == "tool":
            text = _tool_view(text, config)
        elif msg.role == "assistant":
            rendered = _render_assistant(text, msg.tool_calls, blocked_tools, redact_text, marker, config)
            if rendered is None:
                continue
            text = rendered

        group = previous if index < history_size else turns
        if msg.role == "user":
            group.append([])
        elif not group:
            raise ValueError("完整轮次必须以真实用户消息开始")
        group[-1].append(_MessageView(index, f"{role}: {text}", allow_details))
    return previous, turns


def _batches(
    previous: list[list[_MessageView]],
    turns: list[list[_MessageView]],
    config: AlgorithmConfig,
    flush_tail: bool,
    total: int,
) -> tuple[list[_Batch], int]:
    """只在轮次边界切批。返回已封批视图与第一条未消费消息的原始位置。"""
    batches = []
    pending = []
    size = 0

    def freeze() -> None:
        past = previous[-config.history_turn_window :] if config.history_turn_window else []
        old = [msg for turn in past for msg in turn]
        new = [msg for turn in pending for msg in turn]
        batches.append(
            _Batch(
                history="\n".join(f"[{i}] {msg.text}" for i, msg in enumerate(old, 1)),
                new_messages="\n".join(f"[{i}] {msg.text}" for i, msg in enumerate(new, len(old) + 1)),
                suppress_details=not any(msg.allow_details for msg in new),
            )
        )
        previous.extend(pending)
        pending.clear()

    for turn in turns:
        chars = sum(len(msg.text) for msg in turn) + len(turn) - 1
        if pending and size + 1 + chars > config.extract_max_chars:
            freeze()
            size = 0
        size += int(bool(pending)) + chars
        pending.append(turn)
        if len(pending) >= config.batch_turn_threshold or size >= config.extract_max_chars:
            freeze()
            size = 0
    if pending and flush_tail:
        freeze()
    return batches, pending[0][0].index if pending else total


def _validate_extraction(value, *, suppress_details: bool, config: AlgorithmConfig) -> list[dict]:
    """拒绝无效顶层结构；单条不合规则记录兜底并保留同批其他候选。"""
    _object(value, ("memories",))
    if type(value["memories"]) is not list:
        raise PromptValidationError("memories 必须是 JSON 数组")
    approved = []
    for row in value["memories"]:
        try:
            _object(row, ("type", "content"), ("details", "conditions"))
            body = _body({key: val for key, val in row.items() if key != "details"}, TYPES, config)
            if not _is_empty_optional(row.get("details")):
                if body["type"] != "fact":
                    raise PromptValidationError("仅事实允许携带明细")
                details = _string(row["details"])
                if not suppress_details:
                    body["details"] = details
        except PromptValidationError:
            record_output_fallback("drop_invalid_items")
            continue
        approved.append(body)
    return approved


def _extract_candidates(
    payload: dict,
    user_id: str,
    source_type: Literal["auto_extract", "user_write"],
    source_session_ids: Sequence[str],
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None,
    suppress_details: bool = False,
) -> list[MemoryCandidate]:
    """共用会话与纯文本抽取的输出校验、明细脱敏和候选构造。"""
    prompt_name = "extract_session_memories" if source_type == "auto_extract" else "extract_write_memories"
    rows = invoke(
        llm,
        prompt_name,
        payload,
        config,
        hooks=hooks,
        content_types=TYPES,
        validator=partial(_validate_extraction, config=config, suppress_details=suppress_details),
    )
    candidates = []
    marker = config.text("[已脱敏]", "[redacted]")
    sessions = list(dict.fromkeys(source_session_ids))
    for row in rows:
        details = None
        if row.get("details"):
            details = _details([_redact(row["details"], None, marker).strip()], config, deduplicate=False)
        candidates.append(
            MemoryCandidate(
                layer="source",
                type=row["type"],
                source_type=source_type,
                user_id=user_id,
                body=MemoryBody(content=row["content"], conditions=row.get("conditions"), details=details),
                source_session_ids=sessions,
            )
        )
    return candidates


def _validate_date(value: str | None) -> None:
    """仅接受空日期或规范的公历日期字符串。"""
    if value is None:
        return
    try:
        normalized = date.fromisoformat(value).isoformat()
    except (TypeError, ValueError) as exc:
        raise ValueError("日期必须是有效的 YYYY-MM-DD 字符串") from exc
    if value != normalized:
        raise ValueError("日期格式必须为 YYYY-MM-DD")


def extract_session_memories(
    session_id: str,
    session_date: str | None,
    messages: Sequence[SessionMessage | Mapping],
    trigger_reason: Trigger,
    user_id: str,
    config: AlgorithmConfig,
    *,
    llm: LLMInvoker,
    hooks: RuntimeHooks | None = None,
    history: Sequence[SessionMessage | Mapping] = (),
    internal_message_ids: Iterable[str] = (),
    memory_tool_names: Iterable[str] = (),
    no_detail_message_ids: Iterable[str] = (),
    redact_text: Redactor = None,
    elapsed_idle_seconds: float | None = None,
) -> SessionExtractResult:
    """按轮次和字符阈值抽取源记忆，手动、导入结束或空闲到期时封存尾批。

    已消费 ID 覆盖原始新增前缀（含过滤消息），无 ID 时分配本次调用内的临时 ID。
    未消费尾部保留原文及原始 ID，任一批失败时直接上抛，不返回部分游标。
    """
    if trigger_reason not in get_args(Trigger):
        raise ValueError("未知会话抽取触发原因")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("会话 ID 必须为非空字符串")
    _validate_date(session_date)
    if elapsed_idle_seconds is not None and (
        type(elapsed_idle_seconds) not in (int, float)
        or not math.isfinite(elapsed_idle_seconds)
        or elapsed_idle_seconds < 0
    ):
        raise ValueError("空闲时长必须是有限非负数")
    idle_due = trigger_reason == "idle_timeout" and (
        elapsed_idle_seconds is None or elapsed_idle_seconds >= config.batch_idle_seconds
    )
    rows = [SessionMessage.model_validate(row) for row in (*history, *messages)]
    ids = _message_ids(rows)
    previous, turns = _render_turns(
        rows,
        ids,
        len(history),
        config,
        set(internal_message_ids),
        set(memory_tool_names),
        set(no_detail_message_ids),
        redact_text,
    )
    batches, cursor = _batches(
        previous, turns, config, idle_due or trigger_reason in ("manual", "import_end"), len(rows)
    )

    def extract(batch: _Batch) -> list[MemoryCandidate]:
        return _extract_candidates(
            {"session_date": session_date, "history": batch.history, "new_messages": batch.new_messages},
            user_id,
            "auto_extract",
            [session_id],
            config,
            llm=llm,
            hooks=hooks,
            suppress_details=batch.suppress_details,
        )

    if len(batches) > 1 and hooks and hooks.map_ordered:
        results = hooks.map_ordered(extract, batches, config.max_concurrency)
        if len(results) != len(batches):
            raise ValueError("并发抽取返回的批次数量与输入不一致")
    else:
        results = [extract(batch) for batch in batches]
    return SessionExtractResult(
        candidates=[candidate for group in results for candidate in group],
        consumed_message_ids=ids[len(history) : cursor],
        remaining_messages=rows[cursor:],
    )
