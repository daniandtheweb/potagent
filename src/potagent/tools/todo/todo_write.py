"""Todo checklist tool."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Sequence
from typing import Any

from potagent.tools.arguments import check_arguments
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
PARAMETERS: dict[str, Any] = {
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
}


def _prepare_item(item: Any) -> Any:
    """One item with the other harnesses' key and status names turned into ours."""
    if not isinstance(item, dict):
        return item
    content = next((item[key] for key in CONTENT_KEYS if item.get(key)), None)
    status = item.get("status")
    if status is None:
        status = "pending"
    elif isinstance(status, str):
        status = status.strip().lower()
        status = STATUS_ALIASES.get(status, status)
    return {"content": content, "status": status}


def prepare_arguments(args: dict[str, Any]) -> dict[str, Any]:
    """todo_write's arguments as other harnesses' models send them, made ours.

    Codex models send the list as "plan", and some models send it as a
    JSON string.
    """
    todos = args.get("todos", args.get("plan"))
    if isinstance(todos, str):
        with contextlib.suppress(json.JSONDecodeError):
            todos = json.loads(todos)
    if isinstance(todos, list):
        todos = [_prepare_item(item) for item in todos]
    return {"todos": todos}


def parse_todos(args: dict[str, Any]) -> list[TodoItem]:
    """The checklist from checked arguments; ValueError when it is invalid."""
    items: list[TodoItem] = []
    for index, item in enumerate(args["todos"]):
        content = item["content"].strip()
        if not content:
            raise ValueError(f"todos[{index}].content must not be empty")
        items.append(TodoItem(content=content, status=item["status"]))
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
                args = prepare_arguments(json.loads(function.get("arguments") or "{}"))
                items = parse_todos(check_arguments("todo_write", PARAMETERS, args))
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
        parameters=PARAMETERS,
        prepare=prepare_arguments,
        handler=lambda args: _run_todo_write(set_todos, args),
        guidelines=(
            "Use todo_write for tasks with 3 or more steps, not for simple ones.",
        ),
    )
