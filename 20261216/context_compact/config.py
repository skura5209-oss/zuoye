"""Configuration for the compaction pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CompactionConfig:
    """Thresholds used by the four-step compaction pipeline.

    Defaults follow the s08 design:

    * Step 1: > 200,000 chars of tool results in the last batch.
    * Step 2: >= 50 messages, shrink to 30 (head 3 + marker + tail 26).
    * Step 3: over the 50,000-char limit, shrink old results towards 80%.
    * Step 4: still over the limit, summarize with one LLM call.
    * Reactive: a prompt-too-long error allows one summary and one retry.
    """

    # Step 4 / global context budget.
    context_char_limit: int = 50_000
    summary_input_char_limit: int = 80_000
    summary_max_tokens: int = 2_000

    # Step 1: tool_result_budget.
    tool_result_batch_limit: int = 200_000
    large_result_limit: int = 30_000
    keep_result_preview_chars: int = 2_000

    # Step 2: snip_compact.
    snip_trigger_messages: int = 50
    snip_target_messages: int = 30
    snip_head_messages: int = 3

    # Step 3: micro_compact and its zero-API overflow fallback.
    recent_tool_results_kept: int = 3
    micro_compact_min_chars: int = 120
    micro_target_ratio: float = 0.80
    fallback_preview_chars: int = 1_000
    enable_fit_tool_results: bool = True

    # Reactive recovery after prompt_too_long.
    reactive_keep_messages: int = 5
    max_reactive_retries: int = 1

    # On-disk archive locations, relative to the workspace.
    transcript_dir: str = ".transcripts"
    tool_results_dir: str = ".task_outputs/tool-results"

    def __post_init__(self) -> None:
        positive = {
            "context_char_limit": self.context_char_limit,
            "summary_input_char_limit": self.summary_input_char_limit,
            "summary_max_tokens": self.summary_max_tokens,
            "tool_result_batch_limit": self.tool_result_batch_limit,
            "large_result_limit": self.large_result_limit,
            "keep_result_preview_chars": self.keep_result_preview_chars,
            "snip_trigger_messages": self.snip_trigger_messages,
            "snip_target_messages": self.snip_target_messages,
            "reactive_keep_messages": self.reactive_keep_messages,
            "max_reactive_retries": self.max_reactive_retries,
            "fallback_preview_chars": self.fallback_preview_chars,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.snip_head_messages < 0:
            raise ValueError("snip_head_messages must be >= 0")
        if self.recent_tool_results_kept < 1:
            raise ValueError("recent_tool_results_kept must be >= 1")
        if self.micro_compact_min_chars < 0:
            raise ValueError("micro_compact_min_chars must be >= 0")
        if not 0 < self.micro_target_ratio <= 1:
            raise ValueError("micro_target_ratio must be in (0, 1]")
        if not 5 <= self.snip_target_messages < self.snip_trigger_messages:
            raise ValueError(
                "Require 5 <= snip_target_messages < snip_trigger_messages"
            )
        if self.snip_head_messages >= self.snip_target_messages:
            raise ValueError(
                "snip_head_messages must be smaller than snip_target_messages"
            )

    @property
    def snip_tail_messages(self) -> int:
        """Number of recent messages kept by snip_compact (26 by default)."""
        return self.snip_target_messages - self.snip_head_messages - 1

    @property
    def micro_target_chars(self) -> int:
        return int(self.context_char_limit * self.micro_target_ratio)
