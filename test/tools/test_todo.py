"""Tests for the todo_write checklist tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from potagent.tools.registry import ToolRegistry, build_default_registry
from potagent.tools.spec import TodoItem, ToolExecutionResult
from potagent.tools.todo.todo_write import todos_from_messages


@pytest.fixture
def reg(tmp_path: Path) -> ToolRegistry:
    return build_default_registry(tmp_path, enable_web=False)


def write(reg: ToolRegistry, args: object) -> ToolExecutionResult:
    return reg.execute("todo_write", json.dumps(args))


def todo_call(args: object) -> dict[str, object]:
    """An assistant message with one todo_write call, as the agent stores it."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "t",
                "type": "function",
                "function": {"name": "todo_write", "arguments": json.dumps(args)},
            }
        ],
    }


def test_sets_the_list_and_returns_one_line(reg: ToolRegistry) -> None:
    result = write(
        reg,
        {
            "todos": [
                {"content": "Read code", "status": "done"},
                {"content": "Edit code", "status": "in_progress"},
                {"content": "Run tests", "status": "pending"},
                {"content": "Update docs", "status": "skipped"},
                {"content": "Deploy", "status": "failed"},
            ]
        },
    )
    assert not result.is_error
    assert result.output == (
        "Todo list updated: 1/5 done, 1 in progress, 1 pending, 1 skipped, "
        '1 failed. In progress: "Edit code"'
    )
    assert [t.status for t in reg.todos] == [
        "done",
        "in_progress",
        "pending",
        "skipped",
        "failed",
    ]


def test_an_empty_list_clears_it(reg: ToolRegistry) -> None:
    write(reg, {"todos": [{"content": "Step", "status": "pending"}]})
    result = write(reg, {"todos": []})
    assert not result.is_error
    assert result.output == "Cleared todo list."
    assert reg.todos == []


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("completed", "done"),
        ("complete", "done"),
        ("finished", "done"),
        ("cancelled", "skipped"),
        ("canceled", "skipped"),
        ("in-progress", "in_progress"),
        ("active", "in_progress"),
        ("todo", "pending"),
        (" Done ", "done"),
        (None, "pending"),
    ],
)
def test_other_harnesses_status_names(
    reg: ToolRegistry, status: str | None, expected: str
) -> None:
    item = (
        {"content": "Step"} if status is None else {"content": "Step", "status": status}
    )
    result = write(reg, {"todos": [item]})
    assert not result.is_error
    assert reg.todos == [TodoItem("Step", expected)]  # type: ignore[arg-type]


@pytest.mark.parametrize("key", ["description", "step", "task"])
def test_other_harnesses_content_keys(reg: ToolRegistry, key: str) -> None:
    result = write(reg, {"todos": [{key: "Step", "status": "pending"}]})
    assert not result.is_error
    assert reg.todos == [TodoItem("Step", "pending")]


def test_codex_plan_key_and_a_json_string_list(reg: ToolRegistry) -> None:
    assert not write(reg, {"plan": [{"step": "A", "status": "pending"}]}).is_error
    assert reg.todos == [TodoItem("A", "pending")]
    items = json.dumps([{"content": "B", "status": "done"}])
    assert not write(reg, {"todos": items}).is_error
    assert reg.todos == [TodoItem("B", "done")]


def test_no_item_cap_and_duplicates_kept(reg: ToolRegistry) -> None:
    items = [{"content": "Same", "status": "pending"} for _ in range(50)]
    assert not write(reg, {"todos": items}).is_error
    assert len(reg.todos) == 50


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({}, 'todo_write requires "todos": a list of {"content", "status"} items'),
        ({"todos": "soon"}, '"todos" must be a list of {"content", "status"} items'),
        ({"todos": ["Step"]}, 'Item 1 must be an object like {"content", "status"}'),
        (
            {"todos": [{"content": " ", "status": "pending"}]},
            'Item 1 needs a non-empty "content"',
        ),
        (
            {"todos": [{"content": "A", "status": "bogus"}]},
            "Item 1 has status 'bogus'; use one of: "
            "pending, in_progress, done, skipped, failed",
        ),
        (
            {
                "todos": [
                    {"content": "A", "status": "in_progress"},
                    {"content": "B", "status": "active"},
                ]
            },
            'Only one item can be in_progress, got 2: "A", "B"',
        ),
    ],
)
def test_invalid_lists_are_errors_and_keep_the_old_one(
    reg: ToolRegistry, args: object, message: str
) -> None:
    write(reg, {"todos": [{"content": "Old", "status": "pending"}]})
    result = write(reg, args)
    assert result.is_error
    assert message in result.output
    assert reg.todos == [TodoItem("Old", "pending")]


def test_restored_from_the_last_valid_call() -> None:
    messages = [
        {"role": "user", "content": "go"},
        todo_call({"todos": [{"content": "A", "status": "pending"}]}),
        todo_call({"todos": [{"content": "A", "status": "in_progress"}]}),
        # Failed calls set nothing, so the one before counts
        todo_call({"todos": [{"content": "A", "status": "bogus"}]}),
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "todo_write", "arguments": "{broken"}},
                {"function": {"name": "read_file", "arguments": "{}"}},
            ],
        },
    ]
    assert todos_from_messages(messages) == [TodoItem("A", "in_progress")]


def test_nothing_restored_without_a_call_or_when_finished() -> None:
    assert todos_from_messages([{"role": "user", "content": "hi"}]) == []
    finished = todo_call(
        {
            "todos": [
                {"content": "A", "status": "done"},
                {"content": "B", "status": "skipped"},
            ]
        }
    )
    assert todos_from_messages([finished]) == []
    # A failed step stays on show, as it does after a turn
    failed = todo_call({"todos": [{"content": "A", "status": "failed"}]})
    assert todos_from_messages([failed]) == [TodoItem("A", "failed")]
