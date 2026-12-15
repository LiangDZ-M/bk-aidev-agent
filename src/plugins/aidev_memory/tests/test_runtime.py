"""用内存回调验证双语模板、每次尝试的指标及失败契约。"""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from aidev_memory.config import AlgorithmConfig
from aidev_memory.models import MemoryItem
from aidev_memory.prompt_loader import PROMPT_NAMES, PromptValidationError, _object, invoke, render_messages
from aidev_memory.runtime import LLMAttempt, LLMError, LLMRequest, RuntimeHooks, invoke_validated

REQUEST = LLMRequest("extract_behavior_pattern", "系统", "输入")


@pytest.mark.parametrize("language", ["zh", "en"])
def test_packaged_prompts(language: str) -> None:
    """所有任务均可独立渲染，数值占位符和类型规范只能出现在系统指令。"""
    config = AlgorithmConfig(prompt_language=language)
    typed = {
        "extract_session_memories",
        "extract_write_memories",
        "source_memory_merge",
        "derive_memory_merge",
        "dream_derive",
        "dream_review_rewrite",
    }
    assert len(PROMPT_NAMES) == 13
    for name in PROMPT_NAMES:
        system, user = render_messages(
            name, "```样例 {fact_content_max_chars}```", config, content_types=("experience",) if name in typed else ()
        )
        assert system["role"] == "system"
        assert system["content"].startswith("## Role" if language == "en" else "## 角色")
        assert "{memory_content_format}" not in system["content"]
        assert "_max_chars}" not in system["content"]
        assert user["role"] == "user"
        assert "````text" in user["content"] and "{fact_content_max_chars}" in user["content"]


def test_shared_retry_budget() -> None:
    """网络错误、结构错误、可恢复的 JSON 错误共用同一预算。"""
    calls = Mock(side_effect=[TimeoutError(), '{"extra":1}', '说明：{"behavior_pattern":null'])
    events: list[LLMAttempt] = []
    result = invoke(
        calls,
        REQUEST.prompt_name,
        {"source": {"memory_id": "m1", "type": "experience", "content": "示例"}},
        AlgorithmConfig(max_retries=2),
        validator=lambda value: _object(value, ("behavior_pattern",)),
        hooks=RuntimeHooks(on_llm_attempt=events.append),
    )
    assert result == {"behavior_pattern": None}
    assert [event.attempt for event in events] == [1, 2, 3]
    assert [event.status for event in events] == ["failed", "failed", "succeeded"]
    assert not any(event.raw_valid for event in events)
    assert events[-1].fallbacks_applied == ("extract_trailing_json", "append_missing_closing_brace")
    assert len({call.args[0] for call in calls.call_args_list}) == 1
    assert "示例" not in repr(events)


@pytest.mark.parametrize("raw", ['{"a":1,"a":2}', "NaN", "Infinity", "非 JSON", None])
def test_invalid_response_is_not_success(raw: str | None) -> None:
    """非法数字、重复键和无效回复不能伪装成合法空结果。"""
    calls = Mock(return_value=raw)
    with pytest.raises(LLMError) as error:
        invoke_validated(calls, REQUEST, AlgorithmConfig(max_retries=1), dict, None)
    assert calls.call_count == 2
    assert isinstance(error.value.last_error, ValueError)
    assert error.value.__cause__ is error.value.last_error


def test_fatal_and_cancelled() -> None:
    """取消或网关致命异常必须原样抛出，不能被重试逻辑改写。"""
    config = AlgorithmConfig()
    fatal = PermissionError("授权失效")
    llm = Mock(side_effect=fatal)
    with pytest.raises(PermissionError) as error:
        invoke_validated(llm, REQUEST, config, dict, RuntimeHooks(fatal_exceptions=(PermissionError,)))
    assert error.value is fatal
    llm.assert_called_once()

    check = Mock(side_effect=[None, RuntimeError("已取消")])
    llm = Mock(return_value="非法")
    with pytest.raises(RuntimeError, match="已取消"):
        invoke_validated(llm, REQUEST, config, dict, RuntimeHooks(check_cancelled=check))
    llm.assert_called_once()


def test_callback_failure_not_retried() -> None:
    """平台指标异常不计入模型调用次数。"""
    llm = Mock(return_value="{}")
    hooks = RuntimeHooks(on_llm_attempt=Mock(side_effect=ValueError("统计失败")))
    with pytest.raises(ValueError, match="统计失败"):
        invoke_validated(llm, REQUEST, AlgorithmConfig(), dict, hooks)
    llm.assert_called_once()


def test_parallel_fallback_trace() -> None:
    """同一个模板多个并发调用之间不能串用追踪信息。"""

    def run(raw: str) -> LLMAttempt:
        events = []
        hooks = RuntimeHooks(on_llm_attempt=events.append)
        invoke_validated(lambda _: raw, REQUEST, AlgorithmConfig(), dict, hooks)
        return events[0]

    with ThreadPoolExecutor(max_workers=2) as executor:
        clean, repaired = executor.map(run, ["{}", "```json\n[{}]\n```"])
    assert clean.raw_valid and not clean.fallbacks_applied
    assert not repaired.raw_valid
    assert repaired.fallbacks_applied == ("strip_markdown_fence", "unwrap_singleton_list")
    assert clean.prompt_bytes == len("系统输入".encode())


def test_invalid_config_or_payload_fails_before_invocation() -> None:
    """配置及输入错误不应触发模型调用。"""
    for options in ({"max_retries": -1}, {"dream_min_sources": 1}, {"retry_backoff_seconds": float("inf")}):
        with pytest.raises(ValueError):
            AlgorithmConfig(**options)
    llm = Mock()
    with pytest.raises(ValueError, match="预算"):
        invoke(llm, REQUEST.prompt_name, "正文", AlgorithmConfig(), max_payload_bytes=1, validator=dict)
    llm.assert_not_called()


def test_platform_projection_and_validation() -> None:
    """平台存储字段不进入提示词；字段归属和缺少正文仍受校验。"""
    item = MemoryItem.model_validate(
        {"memory_id": "a", "type": "fact", "body": {"content": "正文", "details": "明细"}, "status": "active"}
    )
    assert item.prompt_fields() == {"memory_id": "a", "type": "fact", "content": "正文"}
    assert "status" not in item.model_dump()
    with pytest.raises(ValueError):
        MemoryItem(memory_id="a", type="fact", body={"content": "正文", "conditions": "条件"})
    with pytest.raises(ValueError):
        MemoryItem(memory_id="a").prompt_fields()
    with pytest.raises(PromptValidationError):
        _object({}, ("必填",))
