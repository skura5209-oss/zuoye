"""Middleware contracts and the compaction middleware."""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Sequence

from .compactor import ContextCompactor, is_prompt_too_long
from .messages import Message


@dataclass
class LLMRequestContext:
    """Mutable context passed through the middleware chain for one API call."""

    messages: list[Message]
    active_request: str
    state: dict[str, Any] = field(default_factory=dict)


class LLMMiddleware(ABC):
    """Hooks around a model call.

    ``before_llm`` runs before every attempt, ``after_llm_success`` runs after
    a successful call, and ``on_api_error`` may repair state and request a
    retry by returning ``True``.
    """

    name = "middleware"

    def before_llm(self, context: LLMRequestContext) -> None:
        return None

    def after_llm_success(self, context: LLMRequestContext) -> None:
        return None

    def on_api_error(self, context: LLMRequestContext, error: BaseException) -> bool:
        return False


class MiddlewareStack:
    """Ordered middleware dispatcher used by the agent loop."""

    def __init__(self, middlewares: Sequence[LLMMiddleware] = ()) -> None:
        self.middlewares = list(middlewares)
        names = [middleware.name for middleware in self.middlewares]
        if len(names) != len(set(names)):
            raise ValueError("Middleware names must be unique")

    def before_llm(self, context: LLMRequestContext) -> None:
        for middleware in self.middlewares:
            middleware.before_llm(context)

    def after_llm_success(self, context: LLMRequestContext) -> None:
        for middleware in self.middlewares:
            middleware.after_llm_success(context)

    def on_api_error(self, context: LLMRequestContext, error: BaseException) -> bool:
        for middleware in self.middlewares:
            if middleware.on_api_error(context, error):
                return True
        return False


class ContextCompactionMiddleware(LLMMiddleware):
    """Runs the compaction pipeline before calls and repairs prompt-too-long."""

    name = "context_compaction"

    def __init__(
        self,
        compactor: ContextCompactor,
        *,
        max_reactive_retries: int | None = None,
    ) -> None:
        self.compactor = compactor
        self.max_reactive_retries = (
            compactor.config.max_reactive_retries
            if max_reactive_retries is None
            else max_reactive_retries
        )
        if self.max_reactive_retries < 1:
            raise ValueError("max_reactive_retries must be >= 1")
        self._retry_key = f"{self.name}.reactive_retries"

    def before_llm(self, context: LLMRequestContext) -> None:
        context.messages = self.compactor.prepare(
            context.messages, context.active_request
        )

    def after_llm_success(self, context: LLMRequestContext) -> None:
        context.state[self._retry_key] = 0

    def on_api_error(self, context: LLMRequestContext, error: BaseException) -> bool:
        if not is_prompt_too_long(error):
            return False
        used = int(context.state.get(self._retry_key, 0))
        if used >= self.max_reactive_retries:
            return False
        context.messages = self.compactor.reactive_compact(
            context.messages, context.active_request
        )
        context.state[self._retry_key] = used + 1
        return True
