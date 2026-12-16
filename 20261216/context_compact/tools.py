"""The six built-in agent tools.

The file tools are confined to the workspace. ``bash`` runs a real shell in
the workspace and is intentionally unrestricted apart from its timeout; use
the agent in a workspace you are comfortable executing commands in.
"""

from __future__ import annotations

import glob
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping


class ToolError(Exception):
    """A user-facing tool failure returned to the model as text."""


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    compact_requested: bool = False


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[..., str],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool {name!r} is already registered")
        self._tools[name] = Tool(name, description, input_schema, handler)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self._tools.values()
        ]

    def execute(self, name: str, arguments: Any) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutcome(f"Unknown tool: {name}", is_error=True)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            return ToolOutcome(
                f"Error: arguments for {name} must be an object", is_error=True
            )
        try:
            output = tool.handler(**dict(arguments))
        except ToolError as error:
            return ToolOutcome(f"Error: {error}", is_error=True)
        except TypeError as error:
            return ToolOutcome(
                f"Error: invalid arguments for {name}: {error}", is_error=True
            )
        except Exception as error:  # keep the agent loop alive
            return ToolOutcome(f"Error: {error}", is_error=True)
        content = str(output)
        return ToolOutcome(
            content=content,
            is_error=content.startswith("Error:"),
            compact_requested=name == "compact",
        )

    @classmethod
    def with_defaults(
        cls,
        workspace: str | Path,
        *,
        bash_timeout: float = 120.0,
    ) -> "ToolRegistry":
        root = Path(workspace).expanduser().resolve()
        registry = cls()

        def bash(command: str) -> str:
            try:
                completed = subprocess.run(
                    command,
                    shell=True,
                    cwd=root,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=bash_timeout,
                )
            except subprocess.TimeoutExpired:
                return f"Error: Timeout ({bash_timeout:g}s)"
            output = (completed.stdout + completed.stderr).strip()
            return output or "(no output)"

        def read_file(path: str, limit: int | None = None) -> str:
            file_path = _resolve(root, path)
            try:
                lines = file_path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError as error:
                return f"Error: {error}"
            if limit is not None and limit < len(lines):
                remaining = len(lines) - limit
                lines = lines[:limit] + [f"... ({remaining} more lines)"]
            return "\n".join(lines)

        def write_file(path: str, content: str) -> str:
            file_path = _resolve(root, path)
            try:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                with file_path.open("w", encoding="utf-8", newline="") as handle:
                    handle.write(content)
            except OSError as error:
                return f"Error: {error}"
            return f"Wrote {len(content)} chars to {_display(root, file_path)}"

        def edit_file(path: str, old_text: str, new_text: str) -> str:
            file_path = _resolve(root, path)
            try:
                text = file_path.read_text(encoding="utf-8")
            except OSError as error:
                return f"Error: {error}"
            if old_text not in text:
                return f"Error: text not found in {path}"
            file_path.write_text(
                text.replace(old_text, new_text, 1),
                encoding="utf-8",
                newline="",
            )
            return f"Edited {_display(root, file_path)}"

        def glob_files(pattern: str) -> str:
            try:
                candidates = glob.glob(pattern, root_dir=root, recursive=True)
            except (OSError, ValueError) as error:
                return f"Error: {error}"
            matches: set[str] = set()
            for candidate in candidates:
                candidate_path = Path(candidate)
                if not candidate_path.is_absolute():
                    candidate_path = root / candidate_path
                try:
                    resolved = candidate_path.resolve()
                    if resolved.is_file() and resolved.is_relative_to(root):
                        matches.add(resolved.relative_to(root).as_posix())
                except OSError:
                    continue
            shown = sorted(matches)[:200]
            if len(matches) > 200:
                shown.append("... (more matches omitted; narrow the pattern)")
            return "\n".join(shown) if shown else "(no matches)"

        def compact() -> str:
            return "Compaction requested after this tool batch."

        registry.register(
            "bash",
            "Run a shell command in the workspace.",
            {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            bash,
        )
        registry.register(
            "read_file",
            "Read a UTF-8 text file from the workspace.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
            read_file,
        )
        registry.register(
            "write_file",
            "Write content to a file in the workspace, creating parents.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            write_file,
        )
        registry.register(
            "edit_file",
            "Replace the first exact occurrence of old_text with new_text.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            edit_file,
        )
        registry.register(
            "glob_files",
            "Find files matching a glob pattern; ** matches recursively.",
            {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
            glob_files,
        )
        registry.register(
            "compact",
            "Summarize earlier conversation to free context space.",
            {"type": "object", "properties": {}},
            compact,
        )
        return registry


def _resolve(root: Path, path: str) -> Path:
    if not isinstance(path, str) or not path:
        raise ToolError("path must be a non-empty string")
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve()
    except OSError as error:
        raise ToolError(str(error)) from error
    if not resolved.is_relative_to(root):
        raise ToolError(f"path {path!r} is outside the workspace {root}")
    return resolved


def _display(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path)
