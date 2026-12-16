"""Tests for potagent.oneshot turn runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from potagent.agent import (
    AgentStepStart,
    AgentTurnDone,
    ContextCompacted,
    StepStreamFinished,
    TodoUpdated,
    ToolCall,
    ToolCallFinished,
    ToolCallStarted,
)
from potagent.config import Config
from potagent.images import ImageAttachment
from potagent.oneshot import SessionState, run_turn
from potagent.providers.events import ReasoningDelta, TextDelta, UsageStats
from potagent.providers.types import (
    LlamaError,
    ModelInfo,
    ModelProps,
    ServerInfo,
    ThinkingCaps,
)
from potagent.sessions import SessionRecorder, load_session
from potagent.skills import load_skills
from potagent.tools.spec import TodoItem
from potagent.tree import ConversationTree


class _DummyClient:
    def __init__(
        self, props: object = None, props_error: Exception | None = None
    ) -> None:
        self.props = props
        self.props_error = props_error
        self.props_calls: list[tuple[str | None, bool, bool]] = []

    def get_model_props(
        self,
        model: str | None = None,
        *,
        router_mode: bool = False,
        autoload: bool = True,
    ) -> object:
        self.props_calls.append((model, router_mode, autoload))
        if self.props_error is not None:
            raise self.props_error
        return self.props


def _make_state(
    tmp_path: object,
    *,
    show_reasoning: bool = True,
    server: ServerInfo | None = None,
    models: list[ModelInfo] | None = None,
    active_model: str | None = "model-a",
    n_ctx: int | None = 8192,
    client: object | None = None,
    with_session: bool = False,
) -> SessionState:
    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir(exist_ok=True)
    sessions_dir = Path(str(tmp_path)) / "sessions"
    cfg = Config(workspace=ws, show_reasoning=show_reasoning, sessions_dir=sessions_dir)
    tree = ConversationTree()
    session = (
        SessionRecorder(sessions_dir=sessions_dir, workspace=ws)
        if with_session
        else None
    )
    return SessionState(
        client=client or _DummyClient(),  # type: ignore[arg-type]
        config=cfg,
        server=server or ServerInfo(mode="single", active_model=active_model),
        models=models or [],
        active_model=active_model,
        n_ctx=n_ctx,
        messages=[],
        session=session,
        tree=tree,
    )


def test_run_turn_hides_reasoning_when_disabled(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path, show_reasoning=False)

    def _fake_agent(*_args: object, **_kwargs: object) -> object:
        yield AgentStepStart(step=1)
        yield ReasoningDelta(text="secret thought")
        yield TextDelta(text="Final answer")
        yield StepStreamFinished(
            step=1,
            reasoning="secret thought",
            text="Final answer",
            tool_calls=(),
            finish_reason="stop",
            usage=UsageStats(total_tokens=42),
        )
        state.messages.append({"role": "assistant", "content": "Final answer"})
        yield AgentTurnDone(
            finish_reason="stop", steps=1, usage=UsageStats(total_tokens=42)
        )

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "hello") is True
    out = capsys.readouterr().out
    assert "secret thought" not in out
    assert "[thinking]" not in out
    assert "Final answer" in out
    assert state.tree is not None
    cur = state.tree.get(state.tree.current_id)
    assert cur is not None
    assert all(e.kind != "thinking" for e in cur.chat_entries)
    assert any(
        e.kind == "assistant" and e.text == "Final answer" for e in cur.chat_entries
    )


def test_run_turn_tools_and_todos(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path)
    c1 = ToolCall(id="c1", name="read_file", arguments_raw='{"path": "a.py"}')
    c2 = ToolCall(id="c2", name="run_command", arguments_raw='{"cmd": "pytest"}')

    def _fake_agent(*_args: object, **_kwargs: object) -> object:
        yield AgentStepStart(step=1)
        yield ToolCallStarted(call=c1)
        yield ToolCallFinished(call=c1, output="line1\nline2", is_error=False)
        yield ToolCallStarted(call=c2)
        yield ToolCallFinished(call=c2, output="", is_error=True)
        yield TodoUpdated(
            todos=(
                TodoItem(content="Read code", status="done"),
                TodoItem(content="Run tests", status="in_progress"),
            )
        )
        yield StepStreamFinished(
            step=1,
            reasoning="",
            text="",
            tool_calls=(c1, c2),
            finish_reason="tool_calls",
            usage=UsageStats(total_tokens=100),
        )
        state.messages.append({"role": "assistant", "content": ""})
        yield AgentTurnDone(
            finish_reason="stop", steps=1, usage=UsageStats(total_tokens=100)
        )

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "check") is True
    out = capsys.readouterr().out
    assert "[tool] read_file" in out
    assert "[ok]" in out
    assert "line1" in out
    assert "[tool] run_command" in out
    assert "[error]" in out
    assert "(no output)" in out
    assert "[todo] 1/2 done (Run tests)" in out
    assert state.tree is not None
    cur = state.tree.get(state.tree.current_id)
    assert cur is not None
    assert cur.summary == "(2 tool calls)"
    assert sum(1 for e in cur.chat_entries if e.kind == "tool") == 2


def test_run_turn_compaction_persists_snapshot(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path, with_session=True)

    def _fake_agent(*_args: object, **_kwargs: object) -> object:
        yield ContextCompacted(
            stage="pre_turn",
            tokens_before=5000,
            tokens_after=1200,
            messages_before=10,
            messages_after=3,
        )
        # Keep messages at msg_start_len + 1 to verify compaction still persists.
        yield AgentTurnDone(
            finish_reason="stop", steps=1, usage=UsageStats(total_tokens=1200)
        )

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "compact me") is True
    out = capsys.readouterr().out
    assert "[auto-compacted (pre_turn): 5,000 -> 1,200 tokens]" in out
    assert state.tree is not None
    assert state.tree.has_history()
    assert state.session is not None
    loaded = load_session(state.session.path)
    assert loaded.summary.turn_count == 1
    assert loaded.tree.has_history()


def test_run_turn_keyboard_interrupt_in_tty_reasoning(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    import sys

    state = _make_state(tmp_path)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    def _fake_agent(*_args: object, **_kwargs: object) -> object:
        yield AgentStepStart(step=1)
        yield ReasoningDelta(text="thinking...")
        raise KeyboardInterrupt

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "abort") is False
    out = capsys.readouterr().out
    assert "\033[0m\n[interrupted]\n" in out
    assert "[interrupted]\n\033[0m" not in out
    assert state.messages == []


def test_run_turn_llama_error_rollback_and_preserve(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    # Case 1: error before any assistant message or compaction pops user message.
    state = _make_state(tmp_path)

    def _fail_early(*_args: object, **_kwargs: object) -> object:
        raise LlamaError("boom")
        yield  # pragma: no cover

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fail_early)
    assert run_turn(state, "hello") is False
    assert "[error] boom" in capsys.readouterr().out
    assert state.messages == []

    # Case 2: error after compaction preserves user message.
    state2 = _make_state(tmp_path)

    def _fail_after_compact(*_args: object, **_kwargs: object) -> object:
        yield ContextCompacted(
            stage="pre_turn",
            tokens_before=4000,
            tokens_after=1000,
            messages_before=8,
            messages_after=2,
        )
        raise LlamaError("boom2")

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fail_after_compact)
    assert run_turn(state2, "hello") is False
    assert "[error] boom2" in capsys.readouterr().out
    assert len(state2.messages) == 1


def test_run_turn_cancelled_finish_reason_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path)

    def _cancelled(*_args: object, **_kwargs: object) -> object:
        yield AgentTurnDone(finish_reason="cancelled", steps=1)

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _cancelled)
    assert run_turn(state, "cancel me") is False
    assert state.messages == []


def test_run_turn_router_refreshes_model_props(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    caps = ThinkingCaps(known=True, supports_thinking=True)
    client = _DummyClient(
        props=ModelProps(model_id="m1", n_ctx=32768, thinking_caps=caps)
    )
    state = _make_state(
        tmp_path,
        server=ServerInfo(mode="router"),
        models=[ModelInfo(id="m1", status="unloaded")],
        active_model="m1",
        n_ctx=None,
        client=client,
    )

    def _done(*_args: object, **_kwargs: object) -> object:
        yield AgentTurnDone(finish_reason="stop", steps=1)

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _done)
    assert run_turn(state, "hi") is True
    assert client.props_calls == [("m1", True, False)]
    assert state.n_ctx == 32768
    assert state.thinking_caps.known is True

    # A LlamaError during post-turn props refresh is ignored without failing the turn.
    err_client = _DummyClient(props_error=LlamaError("unavailable"))
    state_err = _make_state(
        tmp_path,
        server=ServerInfo(mode="router"),
        models=[ModelInfo(id="m1", status="unloaded")],
        active_model="m1",
        n_ctx=None,
        client=err_client,
    )
    assert run_turn(state_err, "hi") is True
    assert err_client.props_calls == [("m1", True, False)]
    assert state_err.n_ctx is None


def test_run_turn_interrupt_mid_tool_saves_consistent_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path, with_session=True)

    def _fake_agent(_client: object, messages: list, **_kwargs: object) -> object:
        yield AgentStepStart(step=1)
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": "{}"},
                    }
                ],
            }
        )
        raise KeyboardInterrupt

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "run it") is False
    assert [m["role"] for m in state.messages] == ["user", "assistant", "tool"]
    assert state.messages[-1]["tool_call_id"] == "c1"

    assert state.session is not None
    loaded = load_session(state.session.path)
    cur = loaded.tree.get(loaded.tree.current_id)
    assert cur is not None
    assert [m["role"] for m in cur.messages] == ["user", "assistant", "tool"]


def test_run_turn_passes_read_only_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path)
    state.config.read_only = True
    seen_registries: list[object] = []

    def _fake_agent(_client: object, _messages: list, **kwargs: object) -> object:
        seen_registries.append(kwargs.get("registry"))
        yield AgentTurnDone(finish_reason="stop", steps=1)

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "inspect") is True
    assert len(seen_registries) == 1
    reg = seen_registries[0]
    assert reg is not None
    assert reg.read_only is True  # type: ignore[attr-defined]
    assert "write_file" not in [t.name for t in reg.list_tools()]  # type: ignore[attr-defined]


def test_run_turn_sends_images_after_the_prompt(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path)
    state.vision = True
    seen_vision: list[object] = []
    one = ImageAttachment.from_bytes("image/png", b"\x89PNG\r\n\x1a\n")
    two = ImageAttachment.from_bytes("image/jpeg", b"\xff\xd8\xff")

    def _fake_agent(*_args: object, **kwargs: object) -> object:
        seen_vision.append(kwargs.get("vision"))
        state.messages.append({"role": "assistant", "content": "Two pictures."})
        yield AgentTurnDone(finish_reason="stop", steps=1)

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "describe", [one, two]) is True
    capsys.readouterr()

    assert seen_vision == [True]
    assert state.messages[0]["content"] == [
        {"type": "text", "text": "describe\n[Image #1]"},
        {"type": "image_url", "image_url": {"url": one.data_url}},
        {"type": "text", "text": " [Image #2]"},
        {"type": "image_url", "image_url": {"url": two.data_url}},
    ]
    assert state.tree is not None
    assert state.tree.nodes[1].user_text == "describe\n[Image #1] [Image #2]"

    # A later turn numbers its image after the ones already sent.
    assert run_turn(state, "", [one]) is True
    assert state.messages[2]["content"][0] == {"type": "text", "text": "[Image #3]"}


def test_run_turn_saves_prompt_and_progress_before_the_reply_ends(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path, with_session=True)
    state.config.checkpoint_interval = 1e-9
    assert state.session is not None
    pending = state.session.pending_path
    seen: list[list[str]] = []

    def _contents() -> list[str]:
        data = json.loads(pending.read_text(encoding="utf-8"))
        return [m["content"] for m in data["assistant"]["messages_delta"]]

    def _fake_agent(*_args: object, **_kwargs: object) -> object:
        # Saved as soon as the prompt is sent.
        seen.append(_contents())
        yield AgentStepStart(step=1)
        yield TextDelta(text="Partial")
        yield TextDelta(text=" reply")
        # Backed up while the reply streams, partial text included.
        seen.append(_contents())
        yield StepStreamFinished(
            step=1,
            reasoning="",
            text="Partial reply",
            tool_calls=(),
            finish_reason="stop",
            usage=None,
        )
        state.messages.append({"role": "assistant", "content": "Partial reply"})
        yield AgentTurnDone(finish_reason="stop", steps=1)

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "hello") is True
    capsys.readouterr()
    assert seen == [["hello"], ["hello", "Partial reply"]]
    # The finished turn is in the log and its backup is gone.
    assert not pending.exists()
    loaded = load_session(state.session.path)
    assert loaded.summary.turn_count == 1
    assert loaded.tree.nodes[2].summary == "Partial reply"


def test_run_turn_llama_error_after_tools_still_saves(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path, with_session=True)
    call = ToolCall(id="c1", name="read_file", arguments_raw="{}")

    def _fake_agent(_client: object, messages: list, **_kwargs: object) -> object:
        yield AgentStepStart(step=1)
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            }
        )
        yield ToolCallStarted(call=call)
        messages.append({"role": "tool", "tool_call_id": "c1", "content": "data"})
        yield ToolCallFinished(call=call, output="data", is_error=False)
        raise LlamaError("server went away")

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "read it") is False
    assert "[error] server went away" in capsys.readouterr().out
    assert state.session is not None
    assert not state.session.pending_path.exists()
    loaded = load_session(state.session.path)
    cur = loaded.tree.get(loaded.tree.current_id)
    assert cur is not None
    assert cur.summary == "(1 tool call) [error]"
    assert [m["role"] for m in cur.messages] == ["user", "assistant", "tool"]


def test_run_turn_keeps_prompt_without_reply(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path, with_session=True)

    def _fail_early(*_args: object, **_kwargs: object) -> object:
        raise LlamaError("boom")
        yield  # pragma: no cover

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fail_early)
    assert run_turn(state, "lost prompt?") is False
    capsys.readouterr()
    # The unanswered prompt leaves the context but stays in the tree.
    assert state.messages == []
    assert state.session is not None
    loaded = load_session(state.session.path)
    assert loaded.tree.nodes[1].user_text == "lost prompt?"
    assert loaded.tree.nodes[2].summary == "(empty reply) [error]"
    assert loaded.tree.nodes[2].messages == []


def test_run_turn_saves_before_each_tool_runs(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path, with_session=True)
    state.config.checkpoint_interval = 0  # no periodic backups
    assert state.session is not None
    pending = state.session.pending_path
    call = ToolCall(id="c1", name="run_shell", arguments_raw="{}")
    seen: list[list[str]] = []

    def _fake_agent(_client: object, messages: list, **_kwargs: object) -> object:
        yield AgentStepStart(step=1)
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": "{}"},
                    }
                ],
            }
        )
        yield ToolCallStarted(call=call)
        # The tool is running: its call is already on disk.
        data = json.loads(pending.read_text(encoding="utf-8"))
        seen.append([m["role"] for m in data["assistant"]["messages_delta"]])
        messages.append({"role": "tool", "tool_call_id": "c1", "content": "ok"})
        yield ToolCallFinished(call=call, output="ok", is_error=False)
        yield AgentTurnDone(finish_reason="stop", steps=1)

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "go") is True
    capsys.readouterr()
    assert seen == [["user", "assistant", "tool"]]
    assert not pending.exists()


def test_run_turn_expands_skill_commands(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path)
    folder = Path(str(tmp_path)) / "skills" / "demo"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Demo.\n---\nSkill body.\n", encoding="utf-8"
    )
    state.skills = load_skills([folder.parent])
    seen: list[dict[str, object]] = []

    def _fake_agent(
        _client: object, messages: list[dict[str, object]], **kwargs: object
    ):
        seen.append({"content": messages[-1]["content"], "skills": kwargs["skills"]})
        yield AgentTurnDone(finish_reason="stop", steps=1, usage=None)

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fake_agent)
    assert run_turn(state, "/skill:demo go") is True
    capsys.readouterr()

    content = seen[0]["content"]
    assert isinstance(content, str)
    assert content.startswith('<skill name="demo"')
    assert "Skill body." in content
    assert content.endswith("</skill>\n\ngo")
    assert seen[0]["skills"] == state.skills.skills
    # The chat shows what was typed, not the skill's instructions
    assert state.tree is not None
    cur = state.tree.get(state.tree.current_id)
    assert cur is not None
    assert cur.chat_entries[0].text == "/skill:demo go"


def test_run_turn_unknown_skill_fails_before_sending(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    state = _make_state(tmp_path)

    def _fail(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("nothing should be sent")

    monkeypatch.setattr("potagent.oneshot.run_agent_turn", _fail)
    assert run_turn(state, "/skill:nope") is False
    assert "Error: Unknown skill 'nope'." in capsys.readouterr().err
    assert state.messages == []
