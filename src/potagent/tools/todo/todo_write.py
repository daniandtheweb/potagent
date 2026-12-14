"""Todo checklist update tool."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from potagent.tools.spec import VALID_TODO_STATUSES, TodoItem, ToolSpec

_TODO_GLYPHS = {
    "done": "✓",
    "in_progress": "▸",
    "pending": "○",
    "failed": "✗",
    "skipped": "-",
}


def _parse_todo_items(raw_todos: Any) -> list[TodoItem]:
    if not isinstance(raw_todos, list):
        raise ValueError("todos must be a list")
    if len(raw_todos) > 30:
        raise ValueError("todos exceeds maximum of 30 items")

    parsed: list[TodoItem] = []
    for idx, item in enumerate(raw_todos, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"todo item #{idx} must be an object")
        content = str(item.get("content") or "").strip()
        if not content:
            raise ValueError(f"todo item #{idx} requires non-empty content")
        status_raw = str(item.get("status") or "pending").strip().lower()
        if status_raw == "completed":
            status_raw = "done"
        if status_raw not in VALID_TODO_STATUSES:
            valid = ", ".join(VALID_TODO_STATUSES)
            raise ValueError(
                f"Invalid todo status {status_raw!r} on item #{idx}; "
                f"expected one of: {valid}"
            )
        parsed.append(TodoItem(content=content, status=status_raw))  # type: ignore[arg-type]
    return parsed


def _format_todo_summary(items: list[TodoItem]) -> str:
    if not items:
        return "Cleared todo list."
    done_n = sum(1 for t in items if t.status == "done")
    active_n = sum(1 for t in items if t.status == "in_progress")
    lines = [f"Updated todo list ({done_n}/{len(items)} done, {active_n} in_progress):"]
    for t in items:
        lines.append(f"  {_TODO_GLYPHS[t.status]} [{t.status}] {t.content}")
    return "\n".join(lines)


def _run_todo_write(
    set_todos: Callable[[Sequence[TodoItem]], None],
    args: dict[str, Any],
) -> str:
    parsed = _parse_todo_items(args.get("todos"))
    set_todos(parsed)
    return _format_todo_summary(parsed)


def make_todo_write_tool(
    set_todos: Callable[[Sequence[TodoItem]], None],
) -> ToolSpec:
    """Create the todo_write tool specification bound to a state setter."""
    return ToolSpec(
        name="todo_write",
        description=(
            "Create or update the live task todo checklist displayed to the "
            "user above the prompt."
        ),
        parameters={
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "description": ("Full ordered todo checklist (replaces previous)."),
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "description": "Short task step description.",
                            },
                            "status": {
                                "type": "string",
                                "enum": list(VALID_TODO_STATUSES),
                                "description": "Step state.",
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
            "Use todo_write for multi-step tasks to track a live checklist, "
            "keeping the active step marked in_progress and marking completed "
            "steps done as you work.",
        ),
    )
