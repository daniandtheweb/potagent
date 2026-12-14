"""Tests for the todo_write checklist tool."""

from __future__ import annotations

import json
from pathlib import Path

from potagent.tools.registry import build_default_registry


def test_todo_write_validation_alias_summary_and_clear(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)

    bad_status = reg.execute(
        "todo_write",
        '{"todos": [{"content": "Step 1", "status": "bogus"}]}',
    )
    assert bad_status.is_error
    assert "Invalid todo status" in bad_status.output

    bad_empty = reg.execute(
        "todo_write",
        '{"todos": [{"content": "   ", "status": "pending"}]}',
    )
    assert bad_empty.is_error
    assert "non-empty content" in bad_empty.output

    too_many_items = [{"content": f"Item {i}", "status": "pending"} for i in range(31)]
    too_many = reg.execute(
        "todo_write",
        json.dumps({"todos": too_many_items}),
    )
    assert too_many.is_error
    assert "maximum of 30" in too_many.output

    # Accepts Claude-style "completed" alias normalized to "done".
    ok = reg.execute(
        "todo_write",
        json.dumps(
            {
                "todos": [
                    {"content": "Read file", "status": "completed"},
                    {"content": "Edit code", "status": "in_progress"},
                    {"content": "Run tests", "status": "pending"},
                ]
            }
        ),
    )
    assert not ok.is_error
    assert "1/3 done, 1 in_progress" in ok.output
    assert "✓ [done] Read file" in ok.output
    assert [t.status for t in reg.todos] == ["done", "in_progress", "pending"]

    cleared = reg.execute("todo_write", '{"todos": []}')
    assert not cleared.is_error
    assert cleared.output == "Cleared todo list."
    assert reg.todos == []
