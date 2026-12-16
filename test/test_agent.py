"""Tests for the multi-step UI-agnostic agent loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from potagent.agent import (
    AgentTurnDone,
    ContextCompacted,
    TodoUpdated,
    ToolCall,
    ToolCallFinished,
    ToolCallStarted,
    close_dangling_tool_calls,
    default_system_prompt,
    implicit_system_prompt,
    run_agent_turn,
)
from potagent.compaction import COMPACTION_SUMMARY_HEADER
from potagent.images import ImageAttachment
from potagent.providers.events import (
    ReasoningDelta,
    StreamDone,
    TextDelta,
    ToolCallDelta,
    UsageStats,
)
from potagent.providers.types import LlamaAPIError, StreamCancel
from potagent.skills import Skill
from potagent.tools.registry import build_default_registry


def test_agent_loop_multi_step_and_fallback_ids(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("42 is the answer\n", encoding="utf-8")
    reg = build_default_registry(tmp_path)
    seen_wires: list[list[dict[str, Any]]] = []
    seen_tools: list[list[dict[str, Any]] | None] = []

    class FakeClient:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(
            self,
            messages: list[dict[str, Any]],
            *,
            tools: list[dict[str, Any]] | None = None,
            **_kwargs: Any,
        ) -> Any:
            self.step += 1
            seen_wires.append([dict(m) for m in messages])
            seen_tools.append(tools)
            if self.step == 1:
                # Emit streamed fragments without an explicit tool id.
                yield ToolCallDelta(
                    index=0, id=None, name="read_", arguments_delta='{"'
                )
                yield ToolCallDelta(
                    index=0,
                    id=None,
                    name="file",
                    arguments_delta='path": "note.txt"}',
                )
                yield StreamDone(
                    finish_reason="tool_calls", usage=UsageStats(10, 5, 15)
                )
                return
            yield TextDelta("The answer is 42.")
            yield StreamDone(finish_reason="stop", usage=UsageStats(25, 6, 31))

    messages: list[dict[str, Any]] = [{"role": "user", "content": "Read note.txt"}]
    events = list(
        run_agent_turn(
            FakeClient(),  # type: ignore[arg-type]
            messages,
            registry=reg,
            workspace=tmp_path,
        )
    )

    assert any(isinstance(e, ToolCallDelta) for e in events)
    assert any(isinstance(e, ToolCallStarted) for e in events)
    finished = [e for e in events if isinstance(e, ToolCallFinished)]
    assert len(finished) == 1
    assert finished[0].call.id == "call_1_0"
    assert finished[0].call.name == "read_file"
    assert "42 is the answer" in finished[0].output

    done = events[-1]
    assert isinstance(done, AgentTurnDone)
    assert done.steps == 2

    # Default system prompt sent on the wire without mutating caller messages.
    assert seen_wires[0][0]["role"] == "system"
    assert str(tmp_path.resolve()) in seen_wires[0][0]["content"]
    assert seen_tools[0] is not None and len(seen_tools[0]) == 10
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["tool_calls"][0]["id"] == "call_1_0"
    assert messages[2]["role"] == "tool"
    assert messages[3] == {"role": "assistant", "content": "The answer is 42."}


def test_agent_loop_error_recovery_unbounded_and_cancel(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)

    # Error recovery + unbounded steps beyond old 16-step limit
    class ErrorThenLoopClient:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _messages: list[dict[str, Any]], **_kwargs: Any) -> Any:
            self.step += 1
            if self.step == 1:
                yield ToolCallDelta(
                    index=0, id="c1", name="read_file", arguments_delta="{bad"
                )
                yield ToolCallDelta(
                    index=1, id="c2", name="missing_tool", arguments_delta="{}"
                )
                yield StreamDone(finish_reason="tool_calls")
                return
            if self.step <= 20:
                yield ToolCallDelta(
                    index=0,
                    id=f"c{self.step + 1}",
                    name="list_dir",
                    arguments_delta="{}",
                )
                yield StreamDone(finish_reason="tool_calls")
                return
            yield TextDelta("Done after 20 tool steps.")
            yield StreamDone(finish_reason="stop")

    msgs: list[dict[str, Any]] = [{"role": "user", "content": "loop"}]
    evs = list(
        run_agent_turn(
            ErrorThenLoopClient(),  # type: ignore[arg-type]
            msgs,
            registry=reg,
        )
    )
    tool_res = [e for e in evs if isinstance(e, ToolCallFinished)]
    assert tool_res[0].is_error and "invalid JSON" in tool_res[0].output
    assert tool_res[1].is_error and "unknown tool" in tool_res[1].output
    assert len(tool_res) == 21
    assert all(r.is_error is False for r in tool_res[2:])
    done = evs[-1]
    assert isinstance(done, AgentTurnDone)
    assert done.finish_reason == "stop"
    assert done.steps == 21

    # Cancellation during multi-call execution appends cancelled tool results.
    cancel = StreamCancel()

    class TwoCallCancelClient:
        def stream_chat(self, _messages: list[dict[str, Any]], **_kwargs: Any) -> Any:
            yield ToolCallDelta(index=0, id="k1", name="list_dir", arguments_delta="{}")
            yield ToolCallDelta(index=1, id="k2", name="list_dir", arguments_delta="{}")
            yield StreamDone(finish_reason="tool_calls")

    cancel_msgs: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
    out_events: list[Any] = []
    for ev in run_agent_turn(
        TwoCallCancelClient(),  # type: ignore[arg-type]
        cancel_msgs,
        registry=reg,
        cancel=cancel,
    ):
        out_events.append(ev)
        if isinstance(ev, ToolCallFinished):
            cancel.cancel()

    assert isinstance(out_events[-1], AgentTurnDone)
    assert out_events[-1].finish_reason == "cancelled"
    assert cancel_msgs[-1] == {
        "role": "tool",
        "tool_call_id": "k2",
        "name": "list_dir",
        "content": "[cancelled by user]",
    }


def test_agent_loads_agents_md_and_preserves_thinking(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    global_agents = tmp_path / "global_AGENTS.md"
    global_agents.write_text("Always check tests first.", encoding="utf-8")
    project_agents = ws / "AGENTS.md"
    project_agents.write_text("Project rule: keep diffs tiny.", encoding="utf-8")

    seen_wires: list[list[dict[str, Any]]] = []
    seen_extra: list[dict[str, Any] | None] = []

    class ThinkingClient:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(
            self,
            messages: list[dict[str, Any]],
            *,
            extra_body: dict[str, Any] | None = None,
            **_kwargs: Any,
        ) -> Any:
            self.step += 1
            seen_wires.append([dict(m) for m in messages])
            seen_extra.append(extra_body)
            if self.step == 1:
                yield ReasoningDelta("checking dir first")
                yield ToolCallDelta(
                    index=0, id="t1", name="list_dir", arguments_delta="{}"
                )
                yield StreamDone(finish_reason="tool_calls")
                return
            yield ReasoningDelta("final thought")
            yield TextDelta("All clear.")
            yield StreamDone(finish_reason="stop")

    reg = build_default_registry(ws)
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "status?"}]
    extra = {
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True},
    }
    list(
        run_agent_turn(
            ThinkingClient(),  # type: ignore[arg-type]
            msgs,
            registry=reg,
            workspace=ws,
            agents_file=global_agents,
            project_agents_file=project_agents,
            extra_body=extra,
            preserve_thinking=True,
        )
    )

    sys_msg = seen_wires[0][0]
    assert sys_msg["role"] == "system"
    assert "Always check tests first." in sys_msg["content"]
    assert "Project rule: keep diffs tiny." in sys_msg["content"]
    assert seen_extra[0] == extra
    assert msgs[1]["reasoning_content"] == "checking dir first"
    assert msgs[3] == {
        "role": "assistant",
        "content": "All clear.",
        "reasoning_content": "final thought",
    }

    # With preserve_thinking=False, reasoning_content is stripped from history.
    msgs_no_pres: list[dict[str, Any]] = [{"role": "user", "content": "status?"}]
    list(
        run_agent_turn(
            ThinkingClient(),  # type: ignore[arg-type]
            msgs_no_pres,
            registry=reg,
            workspace=ws,
            preserve_thinking=False,
        )
    )
    assert "reasoning_content" not in msgs_no_pres[1]
    assert "reasoning_content" not in msgs_no_pres[3]


def test_agent_loop_emits_todo_updated(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)

    class TodoClient:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, *_args: Any, **_kwargs: Any) -> Any:
            self.step += 1
            if self.step == 1:
                args = json.dumps(
                    {
                        "todos": [
                            {"content": "Step A", "status": "in_progress"},
                            {"content": "Step B", "status": "pending"},
                        ]
                    }
                )
                yield ToolCallDelta(
                    index=0, id="tc_1", name="todo_write", arguments_delta=args
                )
                yield StreamDone(finish_reason="tool_calls")
                return
            yield TextDelta("Finished.")
            yield StreamDone(finish_reason="stop")

    msgs: list[dict[str, Any]] = [{"role": "user", "content": "do it"}]
    events = list(
        run_agent_turn(
            TodoClient(),  # type: ignore[arg-type]
            msgs,
            registry=reg,
            workspace=tmp_path,
        )
    )
    updates = [e for e in events if isinstance(e, TodoUpdated)]
    assert len(updates) == 1
    assert [(t.content, t.status) for t in updates[0].todos] == [
        ("Step A", "in_progress"),
        ("Step B", "pending"),
    ]


def test_agent_loop_auto_compacts_mid_turn_and_recovers_from_overflow(
    tmp_path: Path,
) -> None:
    (tmp_path / "big.txt").write_text("line\n" * 600, encoding="utf-8")
    reg = build_default_registry(tmp_path)

    # 1. Mid-turn auto-compaction triggered by high usage/estimated tokens
    class MidTurnCompactClient:
        def __init__(self) -> None:
            self.calls = 0

        def stream_chat(self, msgs: list[dict[str, Any]], **kwargs: Any) -> Any:
            self.calls += 1
            if (
                msgs[0]["role"] == "system"
                and "compaction assistant" in msgs[0]["content"]
            ):
                yield TextDelta(
                    "## Goal & Constraints\nRead big.txt\n## Next Steps\nAnswer"
                )
                yield StreamDone(finish_reason="stop")
                return
            if self.calls == 1:
                yield ToolCallDelta(
                    index=0,
                    id="c1",
                    name="read_file",
                    arguments_delta='{"path": "big.txt"}',
                )
                yield StreamDone(
                    finish_reason="tool_calls",
                    usage=UsageStats(
                        prompt_tokens=800,
                        completion_tokens=50,
                        total_tokens=850,
                    ),
                )
                return
            yield TextDelta("All set after compaction.")
            yield StreamDone(finish_reason="stop")

    msgs: list[dict[str, Any]] = [{"role": "user", "content": "Read big.txt"}]
    events = list(
        run_agent_turn(
            MidTurnCompactClient(),  # type: ignore[arg-type]
            msgs,
            registry=reg,
            workspace=tmp_path,
            n_ctx=1000,
            auto_compact=True,
            compact_threshold=0.80,
            keep_recent_ratio=0.10,
        )
    )
    comp_events = [e for e in events if isinstance(e, ContextCompacted)]
    assert len(comp_events) == 1
    assert isinstance(events[-1], AgentTurnDone)
    assert events[-1].finish_reason == "stop"
    assert msgs[-1] == {"role": "assistant", "content": "All set after compaction."}

    # 2. Overflow API error forces compaction and retries once
    class OverflowRetryClient:
        def __init__(self) -> None:
            self.chat_calls = 0

        def stream_chat(self, msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            if (
                msgs[0]["role"] == "system"
                and "compaction assistant" in msgs[0]["content"]
            ):
                yield TextDelta("## Goal & Constraints\nRecovered")
                yield StreamDone(finish_reason="stop")
                return
            self.chat_calls += 1
            if self.chat_calls == 1:
                raise LlamaAPIError(
                    400,
                    "Bad Request",
                    '{"error": {"message": "exceeds the available context size"}}',
                )
            yield TextDelta("Recovered response.")
            yield StreamDone(finish_reason="stop")

    ov_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "new question"},
    ]
    ov_events = list(
        run_agent_turn(
            OverflowRetryClient(),  # type: ignore[arg-type]
            ov_msgs,
            n_ctx=1000,
            auto_compact=True,
            compact_threshold=0.95,
        )
    )
    ov_comp = [e for e in ov_events if isinstance(e, ContextCompacted)]
    assert len(ov_comp) == 1
    assert ov_comp[0].stage == "full"
    assert any(COMPACTION_SUMMARY_HEADER in m.get("content", "") for m in ov_msgs)
    assert ov_msgs[-1] == {"role": "assistant", "content": "Recovered response."}


def test_agent_turn_forwards_on_tool_output(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)
    py = json.dumps(sys.executable)
    script = "import time; print('live_marker', flush=True); time.sleep(0.15)"
    cmd = f"{py} -c {json.dumps(script)}"
    seen: list[tuple[ToolCall, str]] = []

    class ShellToolClient:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, *_args: Any, **_kwargs: Any) -> Any:
            self.step += 1
            if self.step == 1:
                yield ToolCallDelta(
                    index=0,
                    id="tc_out",
                    name="run_shell",
                    arguments_delta=json.dumps({"command": cmd}),
                )
                yield StreamDone(finish_reason="tool_calls")
                return
            yield TextDelta("Done.")
            yield StreamDone(finish_reason="stop")

    msgs: list[dict[str, Any]] = [{"role": "user", "content": "run cmd"}]
    events = list(
        run_agent_turn(
            ShellToolClient(),  # type: ignore[arg-type]
            msgs,
            registry=reg,
            workspace=tmp_path,
            on_tool_output=lambda call, text: seen.append((call, text)),
        )
    )

    assert seen
    assert all(call.id == "tc_out" and call.name == "run_shell" for call, _ in seen)
    assert "live_marker" in "".join(chunk for _, chunk in seen)
    assert events[-1] == AgentTurnDone(finish_reason="stop", steps=2)


def test_agent_turn_tools_disabled_without_registry() -> None:
    class ToolRequestClient:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, *_args: Any, **_kwargs: Any) -> Any:
            self.step += 1
            if self.step == 1:
                yield ToolCallDelta(
                    index=0,
                    id="tc_no_reg",
                    name="read_file",
                    arguments_delta='{"path": "x.txt"}',
                )
                yield StreamDone(finish_reason="tool_calls")
                return
            yield TextDelta("Tools unavailable.")
            yield StreamDone(finish_reason="stop")

    msgs: list[dict[str, Any]] = [{"role": "user", "content": "read x.txt"}]
    events = list(
        run_agent_turn(
            ToolRequestClient(),  # type: ignore[arg-type]
            msgs,
            registry=None,
        )
    )

    finished = [e for e in events if isinstance(e, ToolCallFinished)]
    assert len(finished) == 1
    assert finished[0].is_error is True
    assert finished[0].output == "Error: tools are disabled"
    assert msgs[2] == {
        "role": "tool",
        "tool_call_id": "tc_no_reg",
        "name": "read_file",
        "content": "Error: tools are disabled",
    }
    assert events[-1] == AgentTurnDone(finish_reason="stop", steps=2)


def test_agent_turn_cancel_during_stream_preserves_partial_output() -> None:
    class CancelledStreamClient:
        def stream_chat(self, *_args: Any, **_kwargs: Any) -> Any:
            yield ReasoningDelta("partial thought")
            yield TextDelta("partial answer")
            yield StreamDone(
                finish_reason="cancelled",
                usage=UsageStats(10, 4, 14),
            )

    msgs_pres: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
    events_pres = list(
        run_agent_turn(
            CancelledStreamClient(),  # type: ignore[arg-type]
            msgs_pres,
            preserve_thinking=True,
        )
    )
    assert events_pres[-1] == AgentTurnDone(
        finish_reason="cancelled",
        steps=1,
        usage=UsageStats(10, 4, 14),
    )
    assert msgs_pres[-1] == {
        "role": "assistant",
        "content": "partial answer",
        "reasoning_content": "partial thought",
    }

    msgs_no_pres: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
    list(
        run_agent_turn(
            CancelledStreamClient(),  # type: ignore[arg-type]
            msgs_no_pres,
            preserve_thinking=False,
        )
    )
    assert msgs_no_pres[-1] == {
        "role": "assistant",
        "content": "partial answer",
    }


def test_agent_turn_overflow_error_re_raises_when_not_retryable() -> None:
    overflow_exc = LlamaAPIError(
        400,
        "Bad Request",
        '{"error": {"message": "exceeds the available context size"}}',
    )

    class StreamedBeforeOverflowClient:
        def __init__(self) -> None:
            self.calls = 0

        def stream_chat(self, *_args: Any, **_kwargs: Any) -> Any:
            self.calls += 1
            yield TextDelta("started")
            raise overflow_exc

    streamed_client = StreamedBeforeOverflowClient()
    with pytest.raises(LlamaAPIError):
        list(
            run_agent_turn(
                streamed_client,  # type: ignore[arg-type]
                [
                    {"role": "user", "content": "old"},
                    {"role": "assistant", "content": "reply"},
                    {"role": "user", "content": "new"},
                ],
                n_ctx=1000,
                auto_compact=True,
            )
        )
    assert streamed_client.calls == 1

    class ImmediateOverflowClient:
        def __init__(self) -> None:
            self.calls = 0

        def stream_chat(self, *_args: Any, **_kwargs: Any) -> Any:
            self.calls += 1
            raise overflow_exc
            yield  # pragma: no cover

    no_compact_client = ImmediateOverflowClient()
    with pytest.raises(LlamaAPIError):
        list(
            run_agent_turn(
                no_compact_client,  # type: ignore[arg-type]
                [
                    {"role": "user", "content": "old"},
                    {"role": "assistant", "content": "reply"},
                    {"role": "user", "content": "new"},
                ],
                n_ctx=1000,
                auto_compact=False,
            )
        )
    assert no_compact_client.calls == 1

    uncompactable_client = ImmediateOverflowClient()
    with pytest.raises(LlamaAPIError):
        list(
            run_agent_turn(
                uncompactable_client,  # type: ignore[arg-type]
                [],
                n_ctx=1000,
                auto_compact=True,
            )
        )
    assert uncompactable_client.calls == 1

    class SecondOverflowClient:
        def __init__(self) -> None:
            self.chat_calls = 0

        def stream_chat(self, msgs: list[dict[str, Any]], **_kwargs: Any) -> Any:
            if (
                msgs[0]["role"] == "system"
                and "compaction assistant" in msgs[0]["content"]
            ):
                yield TextDelta("## Goal & Constraints\nCompacted once")
                yield StreamDone(finish_reason="stop")
                return
            self.chat_calls += 1
            raise overflow_exc

    second_overflow_client = SecondOverflowClient()
    with pytest.raises(LlamaAPIError):
        list(
            run_agent_turn(
                second_overflow_client,  # type: ignore[arg-type]
                [
                    {"role": "user", "content": "old"},
                    {"role": "assistant", "content": "reply"},
                    {"role": "user", "content": "new"},
                ],
                n_ctx=1000,
                auto_compact=True,
            )
        )
    assert second_overflow_client.chat_calls == 2


def test_close_dangling_tool_calls_fills_only_missing_results() -> None:
    def _tc(call_id: str, name: str) -> dict[str, object]:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        }

    messages: list[dict[str, object]] = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("c1", "read_file"), _tc("c2", "run_shell")],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "x"},
    ]
    assert close_dangling_tool_calls(messages) == 1
    assert messages[-1] == {
        "role": "tool",
        "tool_call_id": "c2",
        "name": "run_shell",
        "content": "[cancelled by user]",
    }
    assert close_dangling_tool_calls(messages) == 0

    plain: list[dict[str, object]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    assert close_dangling_tool_calls(plain) == 0
    assert len(plain) == 2


def test_implicit_system_prompt_requires_agents_content_in_chat_mode(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "AGENTS.md"
    empty.write_text("  \n", encoding="utf-8")
    filled = tmp_path / "PROJECT.md"
    filled.write_text("Be terse.", encoding="utf-8")

    # Chat-only mode: an empty AGENTS.md adds nothing, a real one does.
    assert (
        implicit_system_prompt([], tmp_path, tools_enabled=False, agents_file=empty)
        is None
    )
    with_project = implicit_system_prompt(
        [],
        tmp_path,
        tools_enabled=False,
        agents_file=empty,
        project_agents_file=filled,
    )
    assert with_project is not None and "Be terse." in with_project

    # Tools on: the default prompt is always sent.
    assert implicit_system_prompt([], tmp_path, tools_enabled=True) is not None
    # An explicit system message or a missing workspace suppresses it.
    explicit = [{"role": "system", "content": "custom"}]
    assert implicit_system_prompt(explicit, tmp_path, tools_enabled=True) is None
    assert implicit_system_prompt([], None, tools_enabled=True) is None


def test_default_system_prompt_composes_sections(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    user_md = tmp_path / "user_AGENTS.md"
    user_md.write_text("Global user rule.", encoding="utf-8")
    proj_md = ws / "AGENTS.md"
    proj_md.write_text("Project rule.", encoding="utf-8")
    claude_md = ws / "CLAUDE.md"
    claude_md.write_text("Claude rule.", encoding="utf-8")

    prompt = default_system_prompt(
        ws,
        registry=build_default_registry(ws),
        agents_file=user_md,
        project_agents_file=proj_md,
        project_claude_file=claude_md,
    )

    assert prompt.startswith("# Potagent\n")
    assert "Active workspace directory:" in prompt
    # Tool section is generated from the active registry.
    assert "# Tool Usage" in prompt
    assert "- Prefer read_file, glob, and grep for file inspection." in prompt
    assert "- Prefer edit_file for targeted changes to existing files." in prompt
    assert "# User Instructions\nGlobal user rule." in prompt
    # Workspace AGENTS.md wins over CLAUDE.md.
    assert "# Project Instructions (AGENTS.md)\nProject rule." in prompt
    assert "Claude rule." not in prompt


def test_default_system_prompt_claude_fallback_and_optional_sections(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    claude_md = ws / "CLAUDE.md"
    claude_md.write_text("Claude rule.", encoding="utf-8")

    prompt = default_system_prompt(ws, project_claude_file=claude_md)
    assert "# Project Instructions (CLAUDE.md)\nClaude rule." in prompt
    assert "# Tool Usage" not in prompt  # no registry -> no section
    assert "# User Instructions" not in prompt

    # An empty AGENTS.md counts as missing: CLAUDE.md takes over.
    (ws / "AGENTS.md").write_text("  \n", encoding="utf-8")
    prompt2 = default_system_prompt(
        ws,
        project_agents_file=ws / "AGENTS.md",
        project_claude_file=claude_md,
    )
    assert "# Project Instructions (CLAUDE.md)" in prompt2
    assert "Claude rule." in prompt2

    # Chat-only mode: a workspace CLAUDE.md alone unlocks the prompt.
    unlocked = implicit_system_prompt(
        [], ws, tools_enabled=False, project_claude_file=claude_md
    )
    assert unlocked is not None and "Claude rule." in unlocked


def test_default_system_prompt_read_only_and_chat_only_tool_omission(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    user_md = tmp_path / "user_AGENTS.md"
    user_md.write_text("Global user rule.", encoding="utf-8")

    ro_reg = build_default_registry(ws, read_only=True)
    ro_prompt = default_system_prompt(ws, registry=ro_reg)
    assert "# Tool Usage" in ro_prompt
    assert "Prefer edit_file" not in ro_prompt
    assert "Prefer read_file, glob, and grep" not in ro_prompt
    assert "Use todo_write for tasks with 3 or more steps" in ro_prompt

    # Passing a registry when tools_enabled=False must not emit # Tool Usage.
    chat_prompt = implicit_system_prompt(
        [],
        ws,
        tools_enabled=False,
        registry=build_default_registry(ws),
        agents_file=user_md,
    )
    assert chat_prompt is not None
    assert "# User Instructions\nGlobal user rule." in chat_prompt
    assert "# Tool Usage" not in chat_prompt


def test_default_system_prompt_deduplicates_same_user_and_project_file(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    agents_md = ws / "AGENTS.md"
    agents_md.write_text("Shared rule.", encoding="utf-8")
    claude_md = ws / "CLAUDE.md"
    claude_md.write_text("Claude rule.", encoding="utf-8")

    prompt_agents = default_system_prompt(
        ws, agents_file=agents_md, project_agents_file=agents_md
    )
    assert "# User Instructions\nShared rule." in prompt_agents
    assert "# Project Instructions" not in prompt_agents

    # Workspace is the config dir: AGENTS.md is user-level, CLAUDE.md is project.
    prompt_cfg_ws = default_system_prompt(
        ws,
        agents_file=agents_md,
        project_agents_file=agents_md,
        project_claude_file=claude_md,
    )
    assert "# User Instructions\nShared rule." in prompt_cfg_ws
    assert "# Project Instructions (CLAUDE.md)\nClaude rule." in prompt_cfg_ws
    assert prompt_cfg_ws.count("Shared rule.") == 1

    prompt_claude = default_system_prompt(
        ws, agents_file=claude_md, project_claude_file=claude_md
    )
    assert "# User Instructions\nClaude rule." in prompt_claude
    assert "# Project Instructions" not in prompt_claude


def test_images_reach_only_a_model_with_vision() -> None:
    image_part = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA"},
    }
    content = [{"type": "text", "text": "what is [Image #1]"}, image_part]
    seen_wires: list[list[dict[str, Any]]] = []

    class FakeClient:
        def stream_chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> Any:
            seen_wires.append(messages)
            yield TextDelta("ok")
            yield StreamDone(finish_reason="stop", usage=None)

    for vision in (False, True, None):
        msgs: list[dict[str, Any]] = [{"role": "user", "content": list(content)}]
        list(run_agent_turn(FakeClient(), msgs, vision=vision))  # type: ignore[arg-type]
        # The history keeps the image whatever the model can do.
        assert msgs[0]["content"] == content

    assert seen_wires[0] == [{"role": "user", "content": "what is [Image #1]"}]
    assert seen_wires[1][0]["content"] == content
    assert seen_wires[2][0]["content"] == content


def test_image_read_by_a_tool_is_shown_only_to_a_vision_model(tmp_path: Path) -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    (tmp_path / "plot.png").write_bytes(png)

    class FakeClient:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _messages: list[dict[str, Any]], **_kwargs: Any) -> Any:
            self.step += 1
            if self.step == 1:
                yield ToolCallDelta(
                    index=0,
                    id="c1",
                    name="read_file",
                    arguments_delta='{"path": "plot.png"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("A plot.")
            yield StreamDone(finish_reason="stop", usage=None)

    def run(vision: bool | None) -> tuple[Any, str]:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": "open plot.png"}]
        events = list(
            run_agent_turn(
                FakeClient(),  # type: ignore[arg-type]
                msgs,
                registry=build_default_registry(tmp_path),
                workspace=tmp_path,
                vision=vision,
            )
        )
        finished = next(e for e in events if isinstance(e, ToolCallFinished))
        assert msgs[2]["role"] == "tool"
        return msgs[2]["content"], finished.output

    label = "[image plot.png: image/png, 1 KB]"
    url = ImageAttachment.from_bytes("image/png", png).data_url
    shown = [
        {"type": "text", "text": label},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    assert run(True) == (shown, label)
    assert run(None) == (shown, label)

    hidden = f"{label}\n[not shown: this model has no vision support]"
    assert run(False) == (hidden, hidden)


def test_default_system_prompt_lists_skills_with_the_tools(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    user_md = tmp_path / "user_AGENTS.md"
    user_md.write_text("Global user rule.", encoding="utf-8")
    skill = Skill("demo", "Demo skill.", tmp_path / "demo" / "SKILL.md")

    prompt = default_system_prompt(
        ws,
        registry=build_default_registry(ws),
        agents_file=user_md,
        skills=[skill],
    )

    assert f"- demo: Demo skill. ({skill.path})" in prompt
    tools_at = prompt.index("# Tool Usage")
    skills_at = prompt.index("# Skills")
    assert tools_at < skills_at < prompt.index("# User Instructions")
    # Skills are read with read_file: without tools they are not listed
    assert "# Skills" not in default_system_prompt(ws, skills=[skill])
