"""用同步模型回调验证会话游标、写入清洗和短句柄消解。"""

import json
from unittest.mock import Mock

import pytest
from aidev_memory.config import AlgorithmConfig
from aidev_memory.models import MemoryBody, MemoryCandidate, MemoryItem, ResolveDecision
from aidev_memory.runtime import LLMError, RuntimeHooks
from aidev_memory.tools.session import SessionMessage, extract_session_memories
from aidev_memory.tools.write import resolve_memory, write_memory


def _user(mid: str, content: str) -> SessionMessage:
    return SessionMessage(message_id=mid, role="user", content=content)


def test_session_ordered_batches_advance_history_and_keep_raw_tail():
    config = AlgorithmConfig(batch_turn_threshold=2, history_turn_window=1, max_concurrency=3)
    messages = [
        _user("u1", "第一轮"),
        SessionMessage(message_id="hidden", role="assistant", content="平台隐藏消息"),
        _user("u2", "第二轮"),
        _user("u3", "第三轮"),
        _user("u4", "第四轮"),
        _user("u5", "尾部 token=raw"),
        SessionMessage(role="assistant", content="尾部回复"),
    ]
    prompts = []

    def llm(request):
        prompts.append(request.user_prompt)
        label = "后批" if "第四轮" in request.user_prompt else "前批"
        return json.dumps({"memories": [{"type": "fact", "content": label}]})

    def reverse_execution(func, batches, concurrency):
        assert concurrency == 3
        return [func(batch) for batch in reversed(batches)][::-1]

    result = extract_session_memories(
        "session",
        "2026-01-01",
        messages,
        "turn_threshold",
        "user",
        config,
        history=[_user("h1", "更早历史"), _user("h2", "最近历史")],
        internal_message_ids=["hidden"],
        llm=llm,
        hooks=RuntimeHooks(map_ordered=reverse_execution),
    )
    assert [item.body.content for item in result.candidates] == ["前批", "后批"]
    assert all(
        item.source_session_ids == ["session"] and item.source_type == "auto_extract" for item in result.candidates
    )
    assert result.consumed_message_ids == ["u1", "hidden", "u2", "u3", "u4"]
    assert result.remaining_messages == messages[5:]
    later, earlier = prompts
    assert "[1] user: 最近历史" in earlier and "[2] user: 第一轮\n[3] user: 第二轮" in earlier
    assert "[1] user: 第二轮" in later and "[2] user: 第三轮\n[3] user: 第四轮" in later
    assert "第一轮" not in later
    assert all(word not in earlier + later for word in ("更早历史", "平台隐藏消息", "尾部"))


def test_session_redaction_tool_pairing_and_detail_policy():
    messages = [
        _user("u", "内部编号 token=original"),
        {
            "role": "assistant",
            "content": "一二三四五",
            "tool_calls": [
                {"id": "a", "name": "memory_search", "arguments": {"q": "隐藏参数"}},
                {"id": "b", "function": {"name": "lookup", "arguments": '{"nested":[{"api_key":"secret"}]}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "隐藏回执"},
        {"role": "tool", "message_id": "t", "tool_call_id": "b", "content": "首中间尾"},
    ]
    config = AlgorithmConfig(
        assistant_head_chars=1,
        assistant_tail_chars=1,
        tool_result_max_bytes=8,
        tool_result_head_bytes=4,
        tool_result_tail_bytes=4,
    )
    llm = Mock(return_value='{"memories":[{"type":"fact","content":"事实","details":"不应保留"}]}')
    result = extract_session_memories(
        "s",
        None,
        messages,
        "manual",
        "u",
        config,
        llm=llm,
        memory_tool_names=["memory_search"],
        no_detail_message_ids=["u", "m1", "t"],
        redact_text=lambda text: text.replace("内部编号", "编号"),
    )
    request = llm.call_args.args[0]
    assert request.prompt_name == "extract_session_memories"
    prompt = request.user_prompt
    assert "编号 token=[已脱敏]" in prompt and '"api_key":"[已脱敏]"' in prompt
    assert all(word not in prompt for word in ("内部编号", "original", "secret", "隐藏", "memory_search"))
    assert "一 [...3 chars omitted...] 五" in prompt
    assert "[3] tool(lookup): 首\n\n[...6 bytes omitted by truncate...]\n\n尾" in prompt
    assert result.consumed_message_ids == ["u", "m1", "m2", "t"]
    assert result.candidates[0].body.details is None
    assert messages[0].content == "内部编号 token=original"


def test_session_char_threshold_never_splits_a_turn():
    llm = Mock(return_value='{"memories":[]}')
    messages = [
        _user("a", "短"),
        _user("b", "超长用户消息" * 10),
        SessionMessage(role="assistant", content="回复"),
        _user("m1", "尾"),
    ]
    result = extract_session_memories(
        "s", None, messages, "char_threshold", "u", AlgorithmConfig(extract_max_chars=12), llm=llm
    )
    assert llm.call_count == 2
    assert "超长用户消息" * 10 + "\n[3] assistant: 回复" in llm.call_args.args[0].user_prompt
    assert result.consumed_message_ids == ["a", "b", "m2"]
    assert result.remaining_messages == messages[-1:]


def test_session_idle_and_failed_batches():
    messages = [_user("first", "甲"), _user("last", "乙")]
    config = AlgorithmConfig(max_retries=0)
    llm = Mock(return_value='{"memories":[]}')
    result = extract_session_memories(
        "s", None, messages, "idle_timeout", "u", config, llm=llm, elapsed_idle_seconds=599
    )
    llm.assert_not_called()
    assert result.remaining_messages == messages and not result.consumed_message_ids
    result = extract_session_memories(
        "s", None, messages, "idle_timeout", "u", config, llm=llm, elapsed_idle_seconds=600
    )
    assert not result.remaining_messages and result.consumed_message_ids == ["first", "last"]
    llm.side_effect = ['{"memories":[]}', '{"memories":null}']
    with pytest.raises(LLMError):
        extract_session_memories(
            "s", None, messages, "import_end", "u", AlgorithmConfig(batch_turn_threshold=1, max_retries=0), llm=llm
        )


def test_structured_write_validates_without_model():
    config = AlgorithmConfig(fact_details_max_chars=28)
    llm = Mock()
    (fact,) = write_memory(
        "u",
        "说明",
        config,
        type="fact",
        details='token="value" ' + "附" * 40,
        source_session_ids=["x", "y", "x"],
        llm=llm,
    )
    assert fact.body.details.startswith('token="[已脱敏]"') and fact.body.details.endswith("...[截断]")
    assert len(fact.body.details) == 28 and fact.source_session_ids == ["x", "y"]
    (experience,) = write_memory("u", "方法", config, type="experience", conditions="前提")
    assert experience.embed_text == "方法\n前提"
    for fields in (
        {"type": "experience", "details": "非法"},
        {"type": "fact", "conditions": "非法"},
        {"details": "非法"},
        {"write_date": "2026-02-30"},
    ):
        with pytest.raises(ValueError):
            write_memory("u", "正文", config, llm=llm, **fields)
    llm.assert_not_called()


def test_text_write_redacts_and_reports_dropped_items():
    attempts = []
    llm = Mock(
        return_value=json.dumps(
            {
                "memories": [
                    {"type": "fact", "content": "说明", "details": "token=inside"},
                    {"type": "user_profile", "content": "错误", "details": "非法"},
                    {"type": "experience", "content": "经验", "conditions": "前提"},
                ]
            }
        )
    )
    result = write_memory(
        "u",
        "Bearer outside",
        AlgorithmConfig(prompt_language="en"),
        llm=llm,
        write_date="2026-02-28",
        source_session_ids=["x", "x"],
        hooks=RuntimeHooks(on_llm_attempt=attempts.append),
    )
    request = llm.call_args.args[0]
    assert request.prompt_name == "extract_write_memories" and "2026-02-28" in request.user_prompt
    assert "outside" not in request.user_prompt and "Bearer [redacted]" in request.user_prompt
    assert [item.type for item in result] == ["fact", "experience"]
    assert result[0].body.details == "token=[redacted]" and result[1].body.conditions == "前提"
    assert all(item.source_type == "user_write" and item.source_session_ids == ["x"] for item in result)
    assert attempts[0].fallbacks_applied == ("drop_invalid_items",)


def test_resolve_fast_paths_and_layer_check():
    config = AlgorithmConfig()
    (candidate,) = write_memory("u", "工作 时间", config, type="fact", details="说明")
    item = MemoryItem(
        memory_id="id", layer="source", type="fact", body=MemoryBody(content="工作\n时间", details="说明")
    )
    llm = Mock()
    skipped = resolve_memory(candidate, [1.0], [item], {"id": [-1.0]}, config, llm=llm)
    assert skipped == ResolveDecision(action="SKIP", target_memory_id="id")
    other = item.model_copy(update={"body": MemoryBody(content="工作 时间")})
    assert resolve_memory(candidate, [1.0], [other], {"id": [-1.0]}, config, llm=llm).action == "ADD"
    with pytest.raises(ValueError):
        resolve_memory(candidate, [1.0], [MemoryItem(memory_id="bad", layer="derived")], {}, config, llm=llm)
    llm.assert_not_called()


def test_resolve_filters_then_decodes_short_handle():
    config = AlgorithmConfig(max_retries=1, resolve_top_k=2)
    candidate = MemoryCandidate(
        layer="derived",
        type="experience",
        source_type="auto_dream",
        user_id="u",
        derive_mode="in_domain",
        from_refs=["source-id"],
        body=MemoryBody(content="新经验", conditions="适用条件一"),
    )
    matches = [
        MemoryItem(memory_id=mid, layer="derived", type="experience", body=MemoryBody(content=text))
        for mid, text in (("far-id", "远项"), ("near-id", "近项"), ("extra-id", "超出上限"))
    ]
    llm = Mock(
        side_effect=['{"action":"UPDATE","target":"near-id"}', '{"action":"UPDATE","target":"m1","thought":"回显"}']
    )
    attempts = []
    decision = resolve_memory(
        candidate,
        [1.0, 0.0],
        matches,
        {"near-id": [1.0, 0.0], "far-id": [0.0, 1.0]},
        config,
        llm=llm,
        hooks=RuntimeHooks(on_llm_attempt=attempts.append),
    )
    assert decision == ResolveDecision(action="UPDATE", target_memory_id="near-id")
    request = llm.call_args.args[0]
    assert request.prompt_name == "memory_resolve"
    assert all(word in request.user_prompt for word in ("derived", "适用条件一", "近项", "m1"))
    assert all(word not in request.user_prompt for word in ("near-id", "source-id", "远项", "超出上限"))
    assert [attempt.status for attempt in attempts] == ["failed", "succeeded"]
    assert attempts[-1].fallbacks_applied == ("ignore_resolve_extra_keys",)


@pytest.mark.parametrize("reply", ['{"action":"UPDATE","target":null}', '{"action":"ADD","target":"m1"}', "not-json"])
def test_resolve_never_guesses_after_failed_validation(reply):
    config = AlgorithmConfig(max_retries=0)
    (candidate,) = write_memory("u", "新内容", config, type="fact")
    match = MemoryItem(memory_id="id", type="fact", layer="source", body=MemoryBody(content="原内容"))
    with pytest.raises(LLMError):
        resolve_memory(candidate, [1.0], [match], {"id": [1.0]}, config, llm=Mock(return_value=reply))
