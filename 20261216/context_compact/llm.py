"""Provider adapters.

The agent and compactor only depend on :class:`LLMClient`. Two small adapters
are included:

* ``OpenAIChatClient`` for OpenAI-compatible chat-completions APIs (DeepSeek,
  OpenAI, local gateways, ...).
* ``AnthropicMessagesClient`` for the Anthropic Messages API.

Both normalize responses to a list of Anthropic-style content blocks
(``text`` / ``tool_use``), which is the format used everywhere else.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

from .messages import text_of


@dataclass
class LLMResponse:
    content: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 8_000,
    ) -> LLMResponse:
        """Run one model call and return normalized content blocks."""


class OpenAIChatClient:
    """Adapter for ``/chat/completions`` style APIs."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        if client is not None:
            self._client = client
            return
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "The openai package is required for OpenAIChatClient. "
                "Install it with: pip install 'context-compact[openai]'"
            ) from exc
        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 8_000,
    ) -> LLMResponse:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_openai_messages(system, messages),
            "max_tokens": max_tokens,
        }
        if tools:
            request["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get(
                            "input_schema", {"type": "object", "properties": {}}
                        ),
                    },
                }
                for tool in tools
            ]
        response = self._client.chat.completions.create(**request)
        choice = response.choices[0]
        message = choice.message
        content: list[dict[str, Any]] = []
        text = getattr(message, "content", None)
        if text:
            content.append({"type": "text", "text": text})
        for index, call in enumerate(getattr(message, "tool_calls", None) or []):
            function = call.function
            raw_arguments = function.arguments or "{}"
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Tool {function.name!r} returned invalid JSON arguments: "
                    f"{raw_arguments!r}"
                ) from exc
            if not isinstance(arguments, dict):
                raise ValueError(
                    f"Tool {function.name!r} arguments must decode to an object"
                )
            content.append(
                {
                    "type": "tool_use",
                    "id": call.id or f"call_{index}",
                    "name": function.name,
                    "input": arguments,
                }
            )
        return LLMResponse(
            content=content,
            stop_reason=getattr(choice, "finish_reason", None),
        )

    @staticmethod
    def _to_openai_messages(
        system: str, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        if system:
            output.append({"role": "system", "content": system})
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                output.append({"role": "system", "content": text_of(content)})
                continue
            if isinstance(content, str) or content is None:
                output.append({"role": role, "content": content or ""})
                continue
            if not isinstance(content, list):
                output.append({"role": role, "content": str(content)})
                continue
            if role == "assistant":
                output.append(OpenAIChatClient._assistant_message(content))
            elif role == "user":
                output.extend(OpenAIChatClient._user_messages(content))
            else:
                output.append(
                    {
                        "role": role,
                        "content": "\n".join(text_of(block) for block in content),
                    }
                )
        return output

    @staticmethod
    def _assistant_message(blocks: list[Any]) -> dict[str, Any]:
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in blocks:
            if not isinstance(block, Mapping):
                continue
            if block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(
                                block.get("input") or {},
                                ensure_ascii=False,
                                default=str,
                            ),
                        },
                    }
                )
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "\n".join(text_parts) if text_parts else None,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        elif message["content"] is None:
            message["content"] = ""
        return message

    @staticmethod
    def _user_messages(blocks: list[Any]) -> list[dict[str, Any]]:
        tool_messages: list[dict[str, Any]] = []
        text_parts: list[str] = []
        for block in blocks:
            if not isinstance(block, Mapping):
                if isinstance(block, str):
                    text_parts.append(block)
                continue
            if block.get("type") == "tool_result":
                tool_message: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": text_of(block.get("content", "")),
                }
                if block.get("is_error"):
                    # Chat-completions tool messages have no portable error
                    # flag; preserving the text is what matters here.
                    tool_message["content"] = f"[tool error]\n{tool_message['content']}"
                tool_messages.append(tool_message)
            elif block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
        output = tool_messages
        if text_parts:
            output.append({"role": "user", "content": "\n".join(text_parts)})
        if not output:
            output.append({"role": "user", "content": ""})
        return output


class AnthropicMessagesClient:
    """Adapter for the Anthropic Messages API."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        if client is not None:
            self._client = client
            return
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "The anthropic package is required for AnthropicMessagesClient. "
                "Install it with: pip install 'context-compact[anthropic]'"
            ) from exc
        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self._client = Anthropic(**kwargs)

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 8_000,
    ) -> LLMResponse:
        request: dict[str, Any] = {
            "model": self.model,
            "system": system,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools:
            request["tools"] = tools
        response = self._client.messages.create(**request)
        content: list[dict[str, Any]] = []
        for block in response.content:
            if isinstance(block, Mapping):
                data = dict(block)
            elif hasattr(block, "model_dump"):
                data = block.model_dump()
            else:
                data = {
                    "type": getattr(block, "type", None),
                    "text": getattr(block, "text", None),
                    "id": getattr(block, "id", None),
                    "name": getattr(block, "name", None),
                    "input": getattr(block, "input", None),
                }
            block_type = data.get("type")
            if block_type == "text":
                content.append({"type": "text", "text": data.get("text", "")})
            elif block_type == "tool_use":
                content.append(
                    {
                        "type": "tool_use",
                        "id": data.get("id", ""),
                        "name": data.get("name", ""),
                        "input": data.get("input") or {},
                    }
                )
        return LLMResponse(
            content=content,
            stop_reason=getattr(response, "stop_reason", None),
        )


def build_client(
    provider: str | None = None, model: str | None = None
) -> tuple[LLMClient, str]:
    """Build a client from CLI arguments / environment variables.

    ``provider`` values: ``openai``, ``openai-compatible``, ``deepseek`` or
    ``anthropic``.
    """
    selected = (provider or os.getenv("LLM_PROVIDER") or "openai").lower()
    selected_model = model or os.getenv("MODEL_ID")
    if not selected_model:
        raise RuntimeError("No model configured. Pass --model or set MODEL_ID.")

    if selected in {"openai", "openai-compatible", "openai_compatible"}:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to .env or set the "
                "environment variable."
            )
        return (
            OpenAIChatClient(
                selected_model,
                api_key=api_key,
                base_url=os.getenv("OPENAI_BASE_URL"),
            ),
            selected_model,
        )
    if selected == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Add it to .env or set the "
                "environment variable."
            )
        return (
            OpenAIChatClient(
                selected_model,
                api_key=api_key,
                base_url=os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
            ),
            selected_model,
        )
    if selected == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to .env or set the "
                "environment variable."
            )
        return (
            AnthropicMessagesClient(
                selected_model,
                api_key=api_key,
                base_url=os.getenv("ANTHROPIC_BASE_URL"),
            ),
            selected_model,
        )
    raise RuntimeError(
        f"Unknown provider {selected!r}. Use openai, deepseek, or anthropic."
    )
