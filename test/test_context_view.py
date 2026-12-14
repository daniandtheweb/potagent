"""Tests for potagent.context_view /context inspection formatting."""

from __future__ import annotations

from typing import Any

import pytest

from potagent.compaction import (
    COMPACTION_SUMMARY_FOOTER,
    COMPACTION_SUMMARY_HEADER,
)
from potagent.context_view import format_context_view


def test_context_view_overview_full_summary_and_indices() -> None:
    plain_msgs = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    assert (
        format_context_view(plain_msgs, mode="summary")
        == "No compaction summary in current context."
    )

    summary_body = "## Goal & Constraints\nKeep API stable\n## Next Steps\nAdd tests"
    compacted_msgs: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"{COMPACTION_SUMMARY_HEADER}\n\n"
                f"{summary_body}\n\n"
                f"{COMPACTION_SUMMARY_FOOTER}"
            ),
        },
        {"role": "assistant", "content": "Understood."},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "checking files",
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc1",
            "name": "read_file",
            "content": (
                "[compacted read_file output (2,000 chars) — re-run tool if needed]"
            ),
        },
    ]
    assert format_context_view(compacted_msgs, mode="summary") == summary_body

    overview = format_context_view(
        compacted_msgs,
        mode="overview",
        n_ctx=16384,
        reported_tokens=900,
        auto_compact=True,
        compact_threshold=0.80,
        implicit_system_prompt="You are Potagent.",
    )
    assert "Context:" in overview
    assert "4 messages (+implicit system" in overview
    assert "last server: 900 tok" in overview
    assert "1 microcompacted" in overview
    assert "── Compacted Summary ──" in overview
    assert "## Goal & Constraints" in overview
    assert "#0 [system (implicit)]" in overview
    assert "#1 [summary]" in overview
    assert "#3 [assistant]" in overview
    assert "+reasoning" in overview
    assert "-> read_file" in overview
    assert "#4 [tool:read_file]" in overview
    assert "microcompacted" in overview

    full = format_context_view(
        compacted_msgs,
        mode="full",
        implicit_system_prompt="You are Potagent.",
    )
    assert "── #0 [system (implicit)]" in full
    assert "You are Potagent." in full
    assert "[reasoning]" in full
    assert "checking files" in full
    assert "-> read_file(" in full

    single_0 = format_context_view(
        compacted_msgs, message_index=0, implicit_system_prompt="You are Potagent."
    )
    assert "#0 [system (implicit)]" in single_0
    assert "You are Potagent." in single_0

    single_3 = format_context_view(compacted_msgs, message_index=3)
    assert "#3 [assistant]" in single_3
    assert "checking files" in single_3

    with pytest.raises(IndexError):
        format_context_view(compacted_msgs, message_index=0)
    with pytest.raises(IndexError):
        format_context_view(compacted_msgs, message_index=99)


def test_context_view_includes_tools_at_top_before_system_prompt() -> None:
    tool_schemas = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the workspace.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search file contents.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    msgs = [{"role": "user", "content": "Hi"}]

    overview_no_tools = format_context_view(
        msgs,
        mode="overview",
        implicit_system_prompt="You are Potagent.",
        tool_schemas=[],
    )
    assert "tool defs" not in overview_no_tools
    assert "── Tool Definitions" not in overview_no_tools

    overview = format_context_view(
        msgs,
        mode="overview",
        n_ctx=16384,
        implicit_system_prompt="You are Potagent.",
        tool_schemas=tool_schemas,
    )
    assert "+implicit system" in overview
    assert "+2 tools" in overview
    assert overview.index("+2 tools") < overview.index("+implicit system")
    assert "Breakdown: tool defs 2" in overview
    assert overview.index("Breakdown: tool defs 2") < overview.index("system 1")
    assert "── Tool Definitions (2," in overview
    assert "read_file, grep" in overview
    # Tools are their own section, not a row under the messages header.
    assert overview.index("── Tool Definitions (2,") < overview.index(
        "── Messages in Context (1) ──"
    )
    assert overview.index("── Messages in Context (1) ──") < overview.index(
        "#0 [system (implicit)]"
    )

    full = format_context_view(
        msgs,
        mode="full",
        implicit_system_prompt="You are Potagent.",
        tool_schemas=tool_schemas,
    )
    assert "── Tools (2," in full
    assert "• read_file (" in full
    assert '"name": "read_file"' in full
    assert "• grep (" in full
    assert full.index("── Tools (") < full.index("── #0 [system (implicit)]")

    # Tools alone still count as non-empty context in full mode.
    tools_only_full = format_context_view([], mode="full", tool_schemas=tool_schemas)
    assert "(no messages in context)" not in tools_only_full
    assert "── Tools (2," in tools_only_full
