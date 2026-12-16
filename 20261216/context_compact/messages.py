"""Small helpers for the Anthropic-style message format used internally.

The compactor works on plain dicts so it can sit between any agent loop and
any provider adapter:

    {"role": "assistant", "content": [{"type": "tool_use", ...}]}
    {"role": "user", "content": [{"type": "tool_result", ...}]}
    {"role": "user", "content": "plain text"}
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

Message = dict[str, Any]
ContentBlock = dict[str, Any]


def user_message(content: str | list[ContentBlock]) -> Message:
    return {"role": "user", "content": content}


def assistant_message(content: str | list[ContentBlock]) -> Message:
    return {"role": "assistant", "content": content}


def tool_use(tool_use_id: str, name: str, arguments: dict[str, Any]) -> ContentBlock:
    return {
        "type": "tool_use",
        "id": tool_use_id,
        "name": name,
        "input": arguments,
    }


def tool_result(tool_use_id: str, content: str) -> ContentBlock:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": content,
    }


def block_type(block: Any) -> str | None:
    if isinstance(block, Mapping):
        value = block.get("type")
        return value if isinstance(value, str) else None
    return getattr(block, "type", None)


def message_blocks(message: Mapping[str, Any]) -> list[Any]:
    content = message.get("content")
    return content if isinstance(content, list) else []


def has_tool_use(message: Mapping[str, Any]) -> bool:
    return message.get("role") == "assistant" and any(
        block_type(block) == "tool_use" for block in message_blocks(message)
    )


def is_tool_result(message: Mapping[str, Any]) -> bool:
    return message.get("role") == "user" and any(
        isinstance(block, Mapping) and block_type(block) == "tool_result"
        for block in message_blocks(message)
    )


def tool_use_blocks(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    if message.get("role") != "assistant":
        return []
    return [
        block
        for block in message_blocks(message)
        if isinstance(block, dict) and block_type(block) == "tool_use"
    ]


def text_of(content: Any) -> str:
    """Return the textual payload of a tool result or content value."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block_type(block) == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
            else:
                parts.append(json.dumps(block, ensure_ascii=False, default=str))
        return "\n".join(parts)
    if isinstance(content, Mapping):
        return json.dumps(content, ensure_ascii=False, default=str)
    return str(content)


def tool_result_text(block: Mapping[str, Any]) -> str:
    return text_of(block.get("content", ""))


def tool_result_blocks(
    messages: Iterable[Mapping[str, Any]],
) -> list[tuple[int, int, dict[str, Any]]]:
    """Return (message index, block index, block) for every tool result."""
    entries: list[tuple[int, int, dict[str, Any]]] = []
    for message_index, message in enumerate(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block_index, block in enumerate(content):
            if isinstance(block, dict) and block_type(block) == "tool_result":
                entries.append((message_index, block_index, block))
    return entries


def unseen_tool_result_positions(
    messages: Sequence[Mapping[str, Any]],
) -> set[tuple[int, int]]:
    """Positions added after the model's most recent assistant response.

    Those results have not been shown to the model yet and are therefore kept
    intact by micro_compact, which only rewrites already-consumed history.
    """
    last_assistant = -1
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            last_assistant = index
            break
    unseen: set[tuple[int, int]] = set()
    for message_index in range(last_assistant + 1, len(messages)):
        message = messages[message_index]
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block_index, block in enumerate(content):
            if isinstance(block, dict) and block_type(block) == "tool_result":
                unseen.add((message_index, block_index))
    return unseen


def estimate_chars(messages: Iterable[Mapping[str, Any]]) -> int:
    """Cheap deterministic context-size proxy, in JSON characters."""
    return len(json.dumps(list(messages), ensure_ascii=False, default=str))


def final_text(content: Iterable[Any]) -> str:
    parts: list[str] = []
    for block in content:
        if isinstance(block, Mapping) and block_type(block) == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(part for part in parts if part)
