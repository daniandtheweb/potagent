"""Tests for context compaction, microcompaction, and token budget helpers."""

from __future__ import annotations

from typing import Any

from potagent.compaction import (
    COMPACTION_SUMMARY_FOOTER,
    COMPACTION_SUMMARY_HEADER,
    COMPACTION_SYSTEM_PROMPT,
    compact_messages,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_tool_tokens,
    estimate_tools_tokens,
    extract_compaction_summary,
    is_compaction_summary_message,
    is_context_overflow_error,
    maybe_auto_compact,
    microcompact_messages,
    split_messages_for_compaction,
)
from potagent.images import IMAGE_TOKEN_ESTIMATE
from potagent.providers.events import StreamDone, TextDelta
from potagent.providers.types import LlamaAPIError, StreamCancel
from potagent.tools.spec import TodoItem


def test_token_estimation_and_overflow_detection() -> None:
    msg = {
        "role": "assistant",
        "content": "a" * 40,
        "reasoning_content": "b" * 20,
        "tool_calls": [
            {"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}
        ],
    }
    est = estimate_message_tokens(msg)
    assert est > 15
    assert estimate_messages_tokens([msg, {"role": "user", "content": "hi"}]) > est
    tool_a = {"type": "function", "function": {"name": "a", "description": "Read"}}
    tool_b = {"type": "function", "function": {"name": "b", "description": "Write"}}
    assert estimate_tools_tokens(None) == 0
    assert estimate_tools_tokens([]) == 0
    assert estimate_tools_tokens([tool_a, tool_b]) == (
        estimate_tool_tokens(tool_a) + estimate_tool_tokens(tool_b)
    )

    assert is_context_overflow_error(
        LlamaAPIError(
            400,
            "Bad Request",
            '{"error": "exceeds the available context size"}',
        )
    )
    assert is_context_overflow_error(
        LlamaAPIError(413, "Payload Too Large", "prompt is too long")
    )
    assert not is_context_overflow_error(
        LlamaAPIError(401, "Unauthorized", "exceeds the available context size")
    )
    assert not is_context_overflow_error(
        LlamaAPIError(400, "Bad Request", "invalid JSON body")
    )
    assert not is_context_overflow_error(RuntimeError("n_ctx"))


def test_split_messages_preserves_system_and_tool_call_groups() -> None:
    tc = {
        "id": "t1",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "", "tool_calls": [tc]},
        {
            "role": "tool",
            "tool_call_id": "t1",
            "name": "read_file",
            "content": "file body",
        },
        {"role": "assistant", "content": "Second answer"},
    ]

    # keep_recent_tokens=0 puts everything non-system into older
    sys_m, older_m, recent_m = split_messages_for_compaction(
        messages, keep_recent_tokens=0
    )
    assert len(sys_m) == 1
    assert len(older_m) == 6
    assert recent_m == []

    # Keeping ~70 tokens preserves trailing tool-call+tool group and final answer
    sys_m2, older_m2, recent_m2 = split_messages_for_compaction(
        messages, keep_recent_tokens=70
    )
    assert len(sys_m2) == 1
    assert len(older_m2) >= 1
    assert recent_m2[0]["role"] == "assistant"
    assert any(m.get("role") == "tool" for m in recent_m2)
    assert recent_m2[-1]["content"] == "Second answer"


def test_microcompact_shrinks_older_tool_outputs_and_reasoning() -> None:
    big = "x" * 1200
    tc = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "thinking...",
            "tool_calls": [tc],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": big},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "q2"},
    ]
    rebuilt, changed = microcompact_messages(messages, keep_recent_tokens=20)
    assert changed is True
    assert "reasoning_content" not in rebuilt[2]
    assert "[compacted read_file output (1,200 chars)" in rebuilt[3]["content"]
    assert rebuilt[-1]["content"] == "q2"
    # Original list was not mutated
    assert messages[3]["content"] == big


def test_compact_messages_prompt_todos_and_role_alternation() -> None:
    seen_calls: list[list[dict[str, Any]]] = []

    class FakeClient:
        def stream_chat(self, msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            seen_calls.append(msgs)
            yield TextDelta("## Goal & Constraints\nFix bug\n## Next Steps\nRun tests")
            yield StreamDone(finish_reason="stop")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Find bug"},
        {"role": "assistant", "content": "Found it in foo.py"},
        {"role": "user", "content": "Now fix it"},
    ]
    todos = (TodoItem(content="Patch foo.py", status="in_progress"),)

    # Empty tail -> summary user + assistant ack
    compacted, res = compact_messages(
        FakeClient(),  # type: ignore[arg-type]
        messages,
        focus="keep foo.py line numbers",
        keep_recent_tokens=0,
        todos=todos,
    )
    assert res.compacted is True
    assert res.stage == "full"
    assert len(seen_calls) == 1
    assert seen_calls[0][0]["content"] == COMPACTION_SYSTEM_PROMPT
    assert "keep foo.py line numbers" in seen_calls[0][1]["content"]
    assert "Patch foo.py" in seen_calls[0][1]["content"]
    assert compacted[0] == {"role": "system", "content": "sys"}
    assert compacted[1]["role"] == "user"
    assert COMPACTION_SUMMARY_HEADER in compacted[1]["content"]
    assert "## Active Todo Checklist" in compacted[1]["content"]
    assert compacted[2]["role"] == "assistant"

    # Assistant tail (mid-turn) -> no extra assistant ack before assistant tail
    tc = {
        "id": "t1",
        "type": "function",
        "function": {"name": "list_dir", "arguments": "{}"},
    }
    mid_turn: list[dict[str, Any]] = [
        {"role": "user", "content": "Start"},
        {"role": "assistant", "content": "Working"},
        {"role": "user", "content": "Continue"},
        {"role": "assistant", "content": "", "tool_calls": [tc]},
        {"role": "tool", "tool_call_id": "t1", "name": "list_dir", "content": "a.py"},
    ]
    compacted_mid, res_mid = compact_messages(
        FakeClient(),  # type: ignore[arg-type]
        mid_turn,
        keep_recent_tokens=35,
    )
    assert res_mid.compacted is True
    assert compacted_mid[0]["role"] == "user"
    assert compacted_mid[1]["role"] == "assistant"
    assert compacted_mid[1]["tool_calls"][0]["id"] == "t1"
    assert compacted_mid[2]["role"] == "tool"


def test_compact_messages_cancelled_leaves_messages_unchanged() -> None:
    cancel = StreamCancel()
    cancel.cancel()

    class CancelledClient:
        def stream_chat(self, _msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            yield TextDelta("partial")
            yield StreamDone(finish_reason="cancelled")

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]
    new_msgs, res = compact_messages(
        CancelledClient(),  # type: ignore[arg-type]
        messages,
        cancel=cancel,
    )
    assert res.compacted is False
    assert new_msgs == messages


def test_maybe_auto_compact_micro_then_full() -> None:
    llm_called = [0]

    class FakeClient:
        def stream_chat(self, _msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            llm_called[0] += 1
            yield TextDelta("## Goal & Constraints\nDone")
            yield StreamDone(finish_reason="stop")

    # Below threshold -> no-op
    small: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    res_none = maybe_auto_compact(
        FakeClient(),  # type: ignore[arg-type]
        small,
        n_ctx=2000,
        current_tokens=100,
    )
    assert res_none.compacted is False
    assert res_none.stage == "none"

    # Large older tool output shrinks below hysteresis via microcompaction
    tc = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }
    micro_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "read big file"},
        {"role": "assistant", "content": "", "tool_calls": [tc]},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": "z" * 4000,
        },
        {"role": "user", "content": "ok next"},
    ]
    res_micro = maybe_auto_compact(
        FakeClient(),  # type: ignore[arg-type]
        micro_msgs,
        n_ctx=1000,
        current_tokens=900,
        threshold=0.80,
        keep_recent_ratio=0.10,
    )
    assert res_micro.compacted is True
    assert res_micro.stage == "micro"
    assert llm_called[0] == 0

    # Force=True skips microcompaction and runs full LLM compaction
    res_full = maybe_auto_compact(
        FakeClient(),  # type: ignore[arg-type]
        micro_msgs,
        n_ctx=1000,
        force=True,
    )
    assert res_full.compacted is True
    assert res_full.stage == "full"
    assert llm_called[0] == 1
    assert COMPACTION_SUMMARY_HEADER in micro_msgs[0]["content"]


def test_maybe_auto_compact_counts_overhead_tokens() -> None:
    class FakeClient:
        def stream_chat(self, _msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            raise AssertionError("microcompaction should suffice")

    def make_msgs() -> list[dict[str, Any]]:
        tc = {
            "id": "c1",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{}"},
        }
        return [
            {"role": "user", "content": "read big file"},
            {"role": "assistant", "content": "", "tool_calls": [tc]},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "name": "read_file",
                "content": "z" * 4000,
            },
            {"role": "user", "content": "ok next"},
        ]

    # Messages alone (~1k tok) sit below 80% of 4k: nothing happens.
    res_msgs_only = maybe_auto_compact(
        FakeClient(),  # type: ignore[arg-type]
        make_msgs(),
        n_ctx=4000,
        keep_recent_ratio=0.05,
    )
    assert res_msgs_only.stage == "none"

    # System prompt + tool defs push the same request over the threshold.
    res = maybe_auto_compact(
        FakeClient(),  # type: ignore[arg-type]
        make_msgs(),
        n_ctx=4000,
        overhead_tokens=2400,
        keep_recent_ratio=0.05,
    )
    assert res.stage == "micro"
    assert res.tokens_before == res_msgs_only.tokens_before + 2400
    assert res.tokens_after >= 2400


def test_summary_detection_and_extraction() -> None:
    plain_msgs = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    assert extract_compaction_summary(plain_msgs) is None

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
    ]
    assert is_compaction_summary_message(compacted_msgs[0]) is True
    assert is_compaction_summary_message(compacted_msgs[1]) is False
    assert extract_compaction_summary(compacted_msgs) == summary_body


def _oversized_tool_turn() -> list[dict[str, Any]]:
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "foo.py"}'},
    }
    return [
        {"role": "user", "content": "fix the bug in foo.py"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": "x" * 24_000,
        },
    ]


def test_auto_compact_keeps_newest_tool_result_over_budget() -> None:
    class FakeClient:
        def stream_chat(self, _msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            yield TextDelta("## Goal & Constraints\nfix foo.py")
            yield StreamDone(finish_reason="stop")

    # The newest tool group (~6k tokens) alone exceeds keep_recent (20% of 8192).
    _sys, older, recent = split_messages_for_compaction(
        _oversized_tool_turn(), keep_recent_tokens=1638
    )
    assert [m["role"] for m in older] == ["user"]
    assert [m["role"] for m in recent] == ["assistant", "tool"]

    for force in (False, True):
        msgs = _oversized_tool_turn()
        maybe_auto_compact(
            FakeClient(),  # type: ignore[arg-type]
            msgs,
            n_ctx=8192,
            current_tokens=7000,
            force=force,
        )
        assert msgs[-1]["role"] == "tool"
        assert msgs[-1]["content"] == "x" * 24_000
        assert msgs[-2]["tool_calls"][0]["id"] == "c1"


def test_auto_compact_noop_when_nothing_older_to_compact() -> None:
    llm_called = [0]

    class FakeClient:
        def stream_chat(self, _msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            llm_called[0] += 1
            yield TextDelta("summary")
            yield StreamDone(finish_reason="stop")

    # A single oversized user message has nothing older to summarize.
    lone: list[dict[str, Any]] = [{"role": "user", "content": "y" * 40_000}]
    res = maybe_auto_compact(
        FakeClient(),  # type: ignore[arg-type]
        lone,
        n_ctx=8192,
        current_tokens=9000,
        force=True,
    )
    assert res.compacted is False
    assert lone == [{"role": "user", "content": "y" * 40_000}]

    # Older context that is already just a summary is not re-summarized.
    msgs = _oversized_tool_turn()
    first = maybe_auto_compact(
        FakeClient(),  # type: ignore[arg-type]
        msgs,
        n_ctx=8192,
        current_tokens=7000,
        force=True,
    )
    assert first.compacted is True
    assert is_compaction_summary_message(msgs[0])
    calls_after_first = llm_called[0]
    again = maybe_auto_compact(
        FakeClient(),  # type: ignore[arg-type]
        msgs,
        n_ctx=8192,
        current_tokens=7000,
        force=True,
    )
    assert again.compacted is False
    assert llm_called[0] == calls_after_first


def _image_message(text: str, payload_chars: int = 400_000) -> dict[str, Any]:
    url = "data:image/png;base64," + "A" * payload_chars
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": url}},
        ],
    }


def test_image_is_estimated_flat_and_dropped_by_compaction() -> None:
    msg = _image_message("what is [Image #1]")
    # 400k chars of base64 would read as 100k tokens if counted as text.
    assert estimate_message_tokens(msg) == IMAGE_TOKEN_ESTIMATE + 4 + 18 // 4

    messages: list[dict[str, Any]] = [
        msg,
        {"role": "assistant", "content": "a cat"},
        {"role": "user", "content": "q2"},
    ]
    rebuilt, changed = microcompact_messages(messages, keep_recent_tokens=2)
    assert changed is True
    assert rebuilt[0] == {"role": "user", "content": "what is [Image #1]"}
    assert isinstance(messages[0]["content"], list)

    seen_prompts: list[str] = []

    class FakeClient:
        def stream_chat(self, msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            seen_prompts.append(msgs[1]["content"])
            yield TextDelta("## Goal & Constraints\nIdentify the picture.")
            yield StreamDone(finish_reason="stop", usage=None)

    _new_msgs, res = compact_messages(
        FakeClient(),  # type: ignore[arg-type]
        messages,
        keep_recent_tokens=2,
    )
    assert res.compacted is True
    assert "[USER]\nwhat is [Image #1]" in seen_prompts[0]
    assert "base64" not in seen_prompts[0]
