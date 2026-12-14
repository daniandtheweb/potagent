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
