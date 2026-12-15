"""Todo checklist tool."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Sequence
from typing import Any

from potagent.tools.spec import VALID_TODO_STATUSES, TodoItem, TodoStatus, ToolSpec

# The status names other harnesses teach models, mapped to ours
STATUS_ALIASES: dict[str, TodoStatus] = {
    "completed": "done",
    "complete": "done",
    "finished": "done",
    "cancelled": "skipped",
    "canceled": "skipped",
    "in-progress": "in_progress",
    "active": "in_progress",
    "todo": "pending",
}
# Gemini CLI calls the text "description", Codex "step"
CONTENT_KEYS = ("content", "description", "step", "task")
ITEM_SHAPE = 'a list of {"content", "status"} items'


def _raw_todos(args: dict[str, Any]) -> list[Any]:
    """The todos argument as a list; Codex models send it as "plan"."""
    raw = args.get("todos", args.get("plan"))
    if raw is None:
        raise ValueError(f'todo_write requires "todos": {ITEM_SHAPE}')
    # Some models send the list as a JSON string
    if isinstance(raw, str):
        with contextlib.suppress(json.JSONDecodeError):
            raw = json.loads(raw)
    if not isinstance(raw, list):
        raise ValueError(f'"todos" must be {ITEM_SHAPE}, got {raw!r}')
    return raw


def _parse_item(item: Any, number: int) -> TodoItem:
    """One checklist item, with the other harnesses' key and status names accepted."""
    if not isinstance(item, dict):
        raise ValueError(
            f'Item {number} must be an object like {{"content", "status"}}'
        )
    content = next((item[key] for key in CONTENT_KEYS if item.get(key)), "")
    content = str(content).strip()
    if not content:
        raise ValueError(f'Item {number} needs a non-empty "content"')
    status = str(item.get("status") or "pending").strip().lower()
    status = STATUS_ALIASES.get(status, status)
    if status not in VALID_TODO_STATUSES:
        raise ValueError(
            f"Item {number} has status {status!r}; "
            f"use one of: {', '.join(VALID_TODO_STATUSES)}"
        )
    return TodoItem(content=content, status=status)  # type: ignore[arg-type]


def parse_todos(args: dict[str, Any]) -> list[TodoItem]:
    """The checklist from todo_write's arguments; ValueError when it is invalid."""
    items = [
        _parse_item(item, number)
        for number, item in enumerate(_raw_todos(args), start=1)
    ]
    active = [item for item in items if item.status == "in_progress"]
    if len(active) > 1:
        # The footer follows a single active step
        names = ", ".join(f'"{item.content}"' for item in active)
        raise ValueError(
            f"Only one item can be in_progress, got {len(active)}: {names}"
        )
    return items


def summarize(items: Sequence[TodoItem]) -> str:
    """One line for the model: the counts, and the step in progress."""
    if not items:
        return "Cleared todo list."
    counts = [f"{sum(item.status == 'done' for item in items)}/{len(items)} done"]
    for status in ("in_progress", "pending", "skipped", "failed"):
        if count := sum(item.status == status for item in items):
            counts.append(f"{count} {status.replace('_', ' ')}")
    line = f"Todo list updated: {', '.join(counts)}."
    active = next((item for item in items if item.status == "in_progress"), None)
    if active is not None:
        line += f' In progress: "{active.content}"'
    return line


def is_finished(items: Sequence[TodoItem]) -> bool:
    """Whether every item is done or skipped, so the list can go."""
    return bool(items) and all(item.status in ("done", "skipped") for item in items)


def todos_from_messages(messages: Sequence[dict[str, Any]]) -> list[TodoItem]:
    """The checklist the last valid todo_write call in messages set.

    A finished list is left out, as it would have been cleared at the start
    of the next turn.
    """
    for message in reversed(messages):
        for call in reversed(message.get("tool_calls") or []):
            function = call.get("function") or {}
            if function.get("name") != "todo_write":
                continue
            try:
                args = json.loads(function.get("arguments") or "{}")
                items = parse_todos(args)
            except (ValueError, TypeError, AttributeError):
                # This call failed, so the one before it set the list
                continue
            return [] if is_finished(items) else items
    return []


def _run_todo_write(
    set_todos: Callable[[Sequence[TodoItem]], None], args: dict[str, Any]
) -> str:
    items = parse_todos(args)
    set_todos(items)
    return summarize(items)


def make_todo_write_tool(
    set_todos: Callable[[Sequence[TodoItem]], None],
) -> ToolSpec:
    """Create the todo_write tool specification bound to a state setter."""
    return ToolSpec(
        name="todo_write",
        description=(
            "Create or update the task checklist the user sees above the prompt. "
            "Use it when a task has 3 or more distinct steps, or the user asks for "
            "several things; skip it for a single, simple task. Send the full list "
            "on every call; it replaces the previous one, and an empty list clears "
            "it. Mark a step in_progress before starting it (one at a time) and done "
            "as soon as it is. Only call it when the list changes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "description": "The full checklist, in order.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "description": "The step, in a few words.",
                            },
                            "status": {
                                "type": "string",
                                "enum": list(VALID_TODO_STATUSES),
                                "description": "The step's state.",
                            },
                        },
                        "required": ["content", "status"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["todos"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_todo_write(set_todos, args),
        guidelines=(
            "Use todo_write for tasks with 3 or more steps, not for simple ones.",
        ),
    )
