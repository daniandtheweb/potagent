"""Core tool specification and todo checklist dataclasses."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from potagent.images import ImageAttachment

VALID_TODO_STATUSES: tuple[str, ...] = (
    "pending",
    "in_progress",
    "done",
    "skipped",
    "failed",
)
TodoStatus = Literal["pending", "in_progress", "done", "skipped", "failed"]
ToolRisk = Literal["read", "write", "exec"]


@dataclass(frozen=True, slots=True)
class TodoItem:
    """Single step in the agent's live todo checklist."""

    content: str
    status: TodoStatus = "pending"


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Result returned by running a registered tool."""

    output: str
    is_error: bool = False
    # Images the tool shows to the model along with its text output
    images: tuple[ImageAttachment, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Definition of a callable agent tool with JSON schema parameters."""

    name: str
    description: str
    parameters: dict[str, Any]
    # Returns the output text, or a full result when there is more to it
    handler: Callable[..., str | ToolExecutionResult]
    # Selection rules surfaced in the system prompt's tool-usage section
    guidelines: tuple[str, ...] = ()
    # Fixes the arguments before they are checked against parameters
    prepare: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    risk: ToolRisk = "read"
    supports_cancel: bool = False
    supports_output_stream: bool = False
