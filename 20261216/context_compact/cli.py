"""Interactive shell for the example coding agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .agent import AgentSession
from .llm import build_client


def load_env_file(workspace: Path) -> bool:
    """Load ``workspace/.env`` without overriding existing environment values."""
    env_file = workspace.expanduser() / ".env"
    if not env_file.is_file():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise RuntimeError(
            "python-dotenv is required to read .env. "
            "Install it with: pip install python-dotenv"
        ) from exc
    load_dotenv(dotenv_path=env_file, override=False)
    return True


def _event_printer(event: str, data: dict[str, Any]) -> None:
    details = " ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in data.items()
    )
    print(f"[compact] {event} {details}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-compact",
        description=(
            "Coding agent with middleware-based context compaction "
            "(budget, snip, micro, summary, reactive retry)."
        ),
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="openai (default), deepseek, or anthropic; also LLM_PROVIDER",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="model id; also MODEL_ID",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="directory used as the agent workspace (default: cwd)",
    )
    parser.add_argument(
        "--once",
        metavar="REQUEST",
        default=None,
        help="run one request and exit instead of starting a REPL",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress compaction events on stderr",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        load_env_file(args.workspace)
        llm, model = build_client(args.provider, args.model)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    session = AgentSession(
        args.workspace,
        llm,
        model,
        on_event=None if args.quiet else _event_printer,
    )
    if args.once is not None:
        try:
            print(session.send(args.once))
        except Exception as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        return 0

    print("Context Compact agent. Enter a request; type q or exit to quit.\n")
    while True:
        try:
            query = input("compact > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not query:
            continue
        if query.lower() in {"q", "exit"}:
            return 0
        try:
            print(session.send(query))
            print()
        except KeyboardInterrupt:
            print("\nInterrupted.", file=sys.stderr)
        except Exception as error:
            print(f"error: {error}", file=sys.stderr)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
