"""UI-agnostic streaming event types for Potagent."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReasoningDelta:
    """Chunk of model reasoning/thinking text."""

    text: str


@dataclass(frozen=True, slots=True)
class TextDelta:
    """Chunk of assistant response text."""

    text: str


@dataclass(frozen=True, slots=True)
class ToolCallDelta:
    """Incremental tool call delta emitted during streaming."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments_delta: str = ""


@dataclass(frozen=True, slots=True)
class UsageStats:
    """Token counts and throughput timings for a completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    prompt_per_second: float | None = None
    predicted_per_second: float | None = None


@dataclass(frozen=True, slots=True)
class UsageProgress:
    """The tokens in the context so far, while a completion is streamed."""

    total_tokens: int


@dataclass(frozen=True, slots=True)
class StreamDone:
    """End-of-stream marker with optional finish reason and usage stats."""

    finish_reason: str | None = None
    usage: UsageStats | None = None


StreamEvent = ReasoningDelta | TextDelta | ToolCallDelta | UsageProgress | StreamDone
