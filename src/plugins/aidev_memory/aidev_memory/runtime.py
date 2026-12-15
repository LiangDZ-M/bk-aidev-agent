"""宿主提供单次调用和运行钩子；SDK 统一控制解析、校验、重试与取消。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Literal, Protocol, TypeVar

from .byte_budget import utf8_bytes
from .config import AlgorithmConfig
from .output_fallbacks import parse_json_with_fallbacks, track_output_fallbacks, unwrap_singleton_object

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class LLMRequest:
    """一次同步调用的模板路由和两条有序消息。"""

    prompt_name: str
    system_prompt: str
    user_prompt: str


LLMInvoker = Callable[[LLMRequest], str]


@dataclass(frozen=True)
class LLMAttempt:
    """一次调用的脱敏指标，原始回复无需修复且校验通过才记为有效。"""

    prompt_name: str
    attempt: int
    status: Literal["succeeded", "failed"]
    duration_seconds: float
    prompt_bytes: int
    raw_valid: bool
    fallbacks_applied: tuple[str, ...]


class OrderedMap(Protocol):
    """由平台执行并发，返回顺序必须与输入一致。"""

    def __call__(self, func: Callable[[T], R], items: list[T], max_concurrency: int, /) -> list[R]: ...


@dataclass(frozen=True)
class RuntimeHooks:
    """可选运行钩子，取消和指标回调抛出的异常不参与重试。"""

    check_cancelled: Callable[[], None] | None = None
    fatal_exceptions: tuple[type[BaseException], ...] = ()
    map_ordered: OrderedMap | None = None
    on_llm_attempt: Callable[[LLMAttempt], None] | None = None


class LLMError(RuntimeError):
    """单步调用耗尽重试，保留最后一次异常供目录规划恢复合法分组。"""

    def __init__(self, prompt_name: str, last_error: Exception) -> None:
        super().__init__(f"{prompt_name} 模型调用或输出校验失败，已耗尽重试次数")
        self.last_error = last_error


class _Attempt:
    """隔离网关异常，解析和校验阶段仅接收预期的输出错误。"""

    def __init__(self, hooks: RuntimeHooks) -> None:
        self.hooks = hooks
        self.calling = True
        self.error: Exception | None = None

    def __enter__(self) -> _Attempt:
        if self.hooks.check_cancelled:
            self.hooks.check_cancelled()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> bool:
        if error is None or not isinstance(error, Exception) or isinstance(error, self.hooks.fatal_exceptions):
            return False
        if not self.calling and not isinstance(error, (ValueError, RecursionError)):
            return False
        self.error = error
        return True


def invoke_validated(
    llm: LLMInvoker,
    request: LLMRequest,
    config: AlgorithmConfig,
    validator: Callable[[object], T],
    hooks: RuntimeHooks | None,
) -> T:
    """共享调用与校验预算；钩子放在容错范围外，保证取消优先于重试和业务降级。"""
    if not callable(llm):
        raise TypeError("需要提供单次同步模型回调 llm")
    hooks = hooks or RuntimeHooks()
    size = utf8_bytes(request.system_prompt) + utf8_bytes(request.user_prompt)
    for number in range(1, config.max_retries + 2):
        start = time.monotonic()
        with track_output_fallbacks() as trace, _Attempt(hooks) as attempt:
            raw = llm(request)
            attempt.calling = False
            if not isinstance(raw, str):
                raise ValueError("模型回调须返回文本")
            decoded = parse_json_with_fallbacks(raw)
            result = validator(unwrap_singleton_object(decoded, request.prompt_name))

        if hooks.on_llm_attempt:
            hooks.on_llm_attempt(
                LLMAttempt(
                    prompt_name=request.prompt_name,
                    attempt=number,
                    status="failed" if attempt.error else "succeeded",
                    duration_seconds=time.monotonic() - start,
                    prompt_bytes=size,
                    raw_valid=attempt.error is None and trace.raw_valid,
                    fallbacks_applied=tuple(trace.applied),
                )
            )
        if hooks.check_cancelled:
            hooks.check_cancelled()
        if attempt.error is None:
            return result
        if number > config.max_retries:
            raise LLMError(request.prompt_name, attempt.error) from attempt.error
        if config.retry_backoff_seconds:
            time.sleep(config.retry_backoff_seconds * number)
    raise RuntimeError("重试预算配置无效")
