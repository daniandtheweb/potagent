"""Tests for TUI slash commands (/tools, /thinking, /model) and notices."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from potagent.config import Config
from potagent.providers.events import (
    ReasoningDelta,
    StreamDone,
    TextDelta,
    ToolCallDelta,
)
from potagent.providers.llamacpp.client import LlamaClient
from potagent.providers.types import ModelProps, ThinkingCaps
from potagent.tui.app import InlineTUI
from potagent.tui.commands import _COMMANDS, handle_slash
from potagent.tui.completions import SLASH_COMMANDS
from potagent.tui.overlays.thinking import (
    format_bool_opt,
    thinking_caps_lines,
    thinking_usage_text,
)
from potagent.ui.ansi import display_width
from test.providers.llamacpp.test_client import _mock_server
from test.tui.helpers import keys_from_text, record_panels


def test_inline_tui_single_mode_model_notice() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        scripted = iter(
            [
                *keys_from_text("/m"),
                ("tab", ""),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(scripted, ("eof", "")),
            size_fn=lambda: (80, 24),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        assert "Single-server mode: qwen-local" in out.getvalue()


def test_tui_agent_loop_and_tools_command(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path))
    (ws / "data.txt").write_text("secret_value=99\n", encoding="utf-8")

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        step = 0

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            nonlocal step
            step += 1
            if step == 1:
                yield ToolCallDelta(
                    index=0,
                    id="tc_1",
                    name="read_file",
                    arguments_delta='{"path": "data.txt"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("Found secret_value=99.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter(
            [
                *keys_from_text("/tools"),
                ("enter", ""),
                *keys_from_text("/tools off"),
                ("enter", ""),
                *keys_from_text("/tools on"),
                ("enter", ""),
                *keys_from_text("check data.txt"),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (80, 26),
            clipboard_fn=lambda _t: None,
        )
        shown = record_panels(monkeypatch)
        tui.run()

        output = out.getvalue()
        assert shown[0][0] == "Agent tools (enabled)"
        assert "• read_file [read]:" in shown[0][1]
        assert "read_file" in output
        assert "path: data.txt" in output
        assert "secret_value=99" in output
        assert "[ Copy ]" in output
        assert "Found secret_value=99." in output
        assert [m["role"] for m in tui.messages] == [
            "user",
            "assistant",
            "tool",
            "assistant",
        ]
        assert tui.messages[1]["tool_calls"][0]["function"]["name"] == "read_file"
        assert "secret_value=99" in tui.messages[2]["content"]


def test_tui_collapse_defaults_and_thinking_config_commands(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha\n", encoding="utf-8")
    cfg_dir = Path(str(tmp_path)) / "cfg"

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        step = 0
        seen_extra: list[object] = []

        def fake_stream(*_args: object, **kwargs: object) -> object:
            nonlocal step
            seen_extra.append(kwargs.get("extra_body"))
            step += 1
            if step == 1:
                yield ReasoningDelta("internal thought")
                yield ToolCallDelta(
                    index=0,
                    id="c1",
                    name="read_file",
                    arguments_delta='{"path": "a.txt"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("All good.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter(
            [
                *keys_from_text("/thinking high"),
                ("enter", ""),
                *keys_from_text("/thinking preserve on"),
                ("enter", ""),
                *keys_from_text("/config"),
                ("enter", ""),
                *keys_from_text("go"),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )

        tui = InlineTUI(
            config=Config(
                server_url=url,
                workspace=ws,
                config_dir=cfg_dir,
                agents_file=cfg_dir / "AGENTS.md",
                project_agents_file=ws / "AGENTS.md",
                collapse_thinking=True,
                collapse_tools=True,
            ),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )
        shown = record_panels(monkeypatch)
        tui.run()

        assert tui.config.thinking_effort == "high"
        assert tui.config.preserve_thinking is True
        assert shown[0][0] == "Config"
        assert str(cfg_dir) in shown[0][1]
        frame = tui._last_frame_plain
        assert any("Thinking..." in ln for ln in frame)
        assert all("internal thought" not in ln for ln in frame)
        assert any("▸" in ln and "read_file" in ln for ln in frame)
        assert all("[ Copy ]" not in ln for ln in frame)
        assert seen_extra[0] == {
            "reasoning_effort": "high",
            "chat_template_kwargs": {
                "reasoning_effort": "high",
                "preserve_thinking": True,
                "preserve_reasoning": True,
            },
        }
        assert tui.messages[1]["reasoning_content"] == "internal thought"


def test_tui_tab_enter_completion_and_model_switch_refreshes_thinking_caps(
    tmp_path: object,
) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()

    qwen_caps = ThinkingCaps(
        known=True,
        supports_thinking=True,
        supports_reasoning_effort=True,
        supports_preserve_reasoning=True,
        effort_levels=("low", "high", "xhigh"),
        effort_rejected=("minimal", "medium", "max"),
        default_enabled=True,
        default_effort="high",
        default_preserve=True,
    )
    plain_caps = ThinkingCaps(
        known=True,
        supports_thinking=False,
        supports_reasoning_effort=False,
        supports_preserve_reasoning=False,
    )

    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        def fake_props_when_ready(target_id: str) -> ModelProps:
            return ModelProps(
                model_id=target_id,
                n_ctx=131072,
                thinking_caps=plain_caps if target_id != "model-a" else qwen_caps,
            )

        client.get_model_props_when_ready = fake_props_when_ready  # type: ignore[method-assign]

        # 1) "/thinking ef" + Enter expands to "/thinking effort ",
        #    "xh" + Tab -> "/thinking effort xhigh", Enter executes.
        # 2) "/thinking preserve o" -> Down to "off" -> Tab + Enter disables preserve.
        # 3) "/thinking effort medium" is rejected cleanly by model caps.
        # 4) "/model 2" switches to gemma-3 and updates thinking_caps to plain_caps.
        keys = iter(
            [
                *keys_from_text("/thinking ef"),
                ("enter", ""),
                *keys_from_text("xh"),
                ("tab", ""),
                ("enter", ""),
                *keys_from_text("/thinking preserve o"),
                ("down", ""),
                ("tab", ""),
                ("enter", ""),
                *keys_from_text("/thinking effort medium"),
                ("enter", ""),
                *keys_from_text("/model 2"),
                ("enter", ""),
                ("tick", ""),
                ("tick", ""),
                ("ctrl+d", ""),
            ]
        )

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="model-a",
            n_ctx=32768,
            thinking_caps=qwen_caps,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )
        # Wait on background model load before quitting if needed.
        orig_run_loop = tui._run_loop

        def _wait_and_run(next_key, *, poll_stdin):
            def _wrapped_key():
                item = next_key()
                if item[0] == "tick":
                    tui._loading_done.wait(timeout=2.0)
                return item

            return orig_run_loop(_wrapped_key, poll_stdin=poll_stdin)

        tui._run_loop = _wait_and_run  # type: ignore[method-assign]
        tui.run()

        output = out.getvalue()
        assert tui.config.preserve_thinking is False
        assert (
            "Unsupported effort 'medium'; supported for this model: "
            "low, high, xhigh." in output
        )
        assert tui.config.thinking_effort == "xhigh"
        assert tui.config.preserve_thinking is False
        assert tui.thinking_caps == plain_caps
        assert "does not support reasoning effort 'xhigh'" in output


def test_thinking_format_and_caps_helpers() -> None:
    assert format_bool_opt(True) == "on"
    assert format_bool_opt(False) == "off"
    assert format_bool_opt(None, True) == "default (on)"
    assert format_bool_opt(None, False) == "default (off)"
    assert format_bool_opt(None) == "default"

    unknown_caps = ThinkingCaps()
    assert thinking_caps_lines(unknown_caps) == []
    assert "Usage: /thinking [" in thinking_usage_text(unknown_caps)

    rich_caps = ThinkingCaps(
        known=True,
        supports_thinking=True,
        supports_reasoning_effort=True,
        supports_preserve_reasoning=False,
        effort_levels=("low", "high"),
        effort_rejected=("medium",),
        default_enabled=True,
        default_effort="high",
        default_preserve=False,
    )
    usage = thinking_usage_text(rich_caps)
    assert "effort <low|high|default>" in usage
    assert "preserve" not in usage
    lines = thinking_caps_lines(rich_caps)
    assert "thinking=yes" in lines[0]
    assert "effort=[low, high]" in lines[0]
    assert "preserve=no" in lines[0]
    assert "rejected effort: medium" in lines[1]
    assert "enabled=on" in lines[2]


def test_handle_slash_exit_unknown_and_single_mode_unload() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            clipboard_fn=lambda _t: None,
        )

        def nk() -> tuple[str, str]:
            return ("eof", "")

        assert handle_slash(tui, "/exit", nk) is False
        assert handle_slash(tui, "/quit", nk) is False

        assert handle_slash(tui, "/bogus", nk) is True
        assert any("Unknown command '/bogus'" in e.text for e in tui._chat_entries)

        assert handle_slash(tui, "/unload qwen-local", nk) is True
        assert any(
            "/unload is only available in router mode." in e.text
            for e in tui._chat_entries
        )


def test_setting_confirmations_go_to_the_notice_not_the_chat() -> None:
    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=client.detect_server(),
            models=client.list_models(),
            active_model="model-a",
            n_ctx=32768,
            out=io.StringIO(),
            size_fn=lambda: (80, 24),
            clipboard_fn=lambda _t: None,
        )
        tui.thinking_caps = ThinkingCaps(
            known=True,
            supports_thinking=True,
            supports_preserve_reasoning=True,
            effort_levels=("low", "high"),
        )
        expected = [
            ("/thinking on", "Thinking enabled."),
            ("/thinking off", "Thinking disabled."),
            ("/thinking default", "Thinking reset to server defaults."),
            ("/thinking effort high", "Thinking effort set to high."),
            ("/thinking low", "Thinking effort set to low."),
            ("/thinking effort default", "Thinking effort reset to default."),
            ("/thinking preserve on", "Preserve thinking enabled."),
            ("/thinking preserve off", "Preserve thinking disabled."),
            (
                "/thinking preserve default",
                "Preserve thinking reset to server default.",
            ),
            ("/tools off", "Agent tools disabled (chat-only mode)."),
            ("/tools on", "Agent tools enabled."),
            (
                "/readonly on",
                "Read-only mode enabled (file writes and shell disabled).",
            ),
            ("/readonly", "Read-only mode disabled (all tools available)."),
            ("/todo clear", "Todo list cleared."),
            ("/todo", "No active todo items."),
            ("/context summary", "No compaction summary in current context."),
            ("/unload model-a", "Unloaded model-a."),
        ]
        for cmd, notice in expected:
            tui._hint_notice = None
            assert handle_slash(tui, cmd, lambda: ("eof", "")) is True
            assert tui._hint_notice == notice, cmd
        assert tui._chat_entries == []


def test_command_errors_stay_in_the_chat() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=client.detect_server(),
            models=client.list_models(),
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            size_fn=lambda: (80, 24),
            clipboard_fn=lambda _t: None,
        )
        tui.thinking_caps = ThinkingCaps(known=True, supports_thinking=False)
        for cmd in ("/thinking on", "/readonly maybe"):
            assert handle_slash(tui, cmd, lambda: ("eof", "")) is True
        assert tui._hint_notice is None
        texts = [e.text for e in tui._chat_entries]
        assert any("Thinking is not supported by the active model." in t for t in texts)
        assert any("Usage: /readonly [on|off]" in t for t in texts)


def test_help_lists_every_command_in_aligned_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=client.detect_server(),
            models=client.list_models(),
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            size_fn=lambda: (100, 24),
            clipboard_fn=lambda _t: None,
        )
        shown = record_panels(monkeypatch)
        assert handle_slash(tui, "/help", lambda: ("eof", "")) is True

    [(title, body)] = shown
    assert title == "Commands"
    rows = body.split("\n")
    words = set(body.split())
    # Every name the commands answer to, handled in the table or by
    # handle_slash itself, is in the help.
    for name in [*_COMMANDS, "/compact", "/exit", "/quit"]:
        assert name in words, name
    desc_col = rows[0].index("Select and load")
    for cmd in SLASH_COMMANDS:
        row = next(r for r in rows if r.startswith(f"{cmd.name} "))
        # The description starts in the same column on every row.
        assert row[desc_col - 1] == " ", cmd.name
        assert row[desc_col:].split()[0] == cmd.description.split()[0], cmd.name
        if cmd.args:
            assert cmd.args in row
    assert all(display_width(row) <= 96 for row in rows)


def test_props_without_model_in_router_mode_does_not_crash() -> None:
    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=client.detect_server(),
            models=client.list_models(),
            active_model=None,
            n_ctx=None,
            out=io.StringIO(),
            size_fn=lambda: (80, 24),
            clipboard_fn=lambda _t: None,
        )
        appended: list[str] = []
        tui._append_chat = lambda *lines: appended.extend(lines)  # type: ignore[method-assign]

        assert handle_slash(tui, "/props", lambda: ("eof", "")) is True
        assert any("No model selected" in ln for ln in appended)


def test_numeric_command_arguments_reject_non_ascii_digits() -> None:
    from potagent.tui.completions import parse_index, resolve_model_arg

    sup2 = chr(0xB2)  # superscript two: str.isdigit() is True, int() raises
    assert parse_index("12") == 12
    assert parse_index("0") == 0
    assert parse_index(sup2) is None
    assert parse_index("") is None
    assert parse_index("-1") is None
    assert parse_index("9" * 5000) is None

    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        models = client.list_models()
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=client.detect_server(),
            models=models,
            active_model="model-a",
            n_ctx=32768,
            out=io.StringIO(),
            size_fn=lambda: (80, 24),
            clipboard_fn=lambda _t: None,
        )
        assert resolve_model_arg(sup2, models) == sup2
        tui._tree.record_turn(
            user_text="hi",
            assistant_summary="hello",
            messages=[],
            chat_entries=[],
            next_entry_id=1,
        )
        appended: list[str] = []
        tui._append_chat = lambda *lines: appended.extend(lines)  # type: ignore[method-assign]

        for cmd in (f"/context {sup2}", f"/tree {sup2}", "/context " + "9" * 5000):
            assert handle_slash(tui, cmd, lambda: ("eof", "")) is True
        joined = "\n".join(appended)
        assert "Usage: /context" in joined
        assert "Unknown tree node" in joined


def test_tui_readonly_command_blocks_writes_and_updates_views(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        step = 0
        seen_tools_in_requests: list[list[str]] = []

        def fake_stream(*_args: object, **kwargs: object) -> object:
            nonlocal step
            tools_arg = kwargs.get("tools") or []
            seen_tools_in_requests.append(
                [t["function"]["name"] for t in tools_arg]  # type: ignore[index]
            )
            step += 1
            if step == 1:
                yield ToolCallDelta(
                    index=0,
                    id="tc_w",
                    name="write_file",
                    arguments_delta='{"path": "blocked.txt", "content": "nope"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("Write was blocked.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter(
            [
                *keys_from_text("/readonly"),
                ("enter", ""),
                *keys_from_text("/config"),
                ("enter", ""),
                *keys_from_text("/tools"),
                ("enter", ""),
                *keys_from_text("/readonly bogus"),
                ("enter", ""),
                *keys_from_text("try writing"),
                ("enter", ""),
                *keys_from_text("/readonly off"),
                ("enter", ""),
                *keys_from_text("/tools"),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (100, 30),
            clipboard_fn=lambda _t: None,
        )
        shown = record_panels(monkeypatch)
        tui.run()

        output = out.getvalue()
        assert [title for title, _body in shown] == [
            "Config",
            "Agent tools (enabled, read-only)",
            "Agent tools (enabled)",
        ]
        assert "read_only=on" in shown[0][1]
        assert "Usage: /readonly [on|off]" in output
        tools_body = shown[2][1]
        assert "read_file [read]:" in tools_body
        assert "write_file [write]:" in tools_body
        assert "run_shell [exec]:" in tools_body
        assert not (ws / "blocked.txt").exists()
        assert "disabled in read-only mode" in tui.messages[2]["content"]
        assert "write_file" not in seen_tools_in_requests[0]
        assert "run_shell" not in seen_tools_in_requests[0]

        # Footer reflects read-only badge when enabled and omits it when off.
        tui._read_only = True
        assert "read-only" in tui._build_status_bar().model_section
        tui._read_only = False
        assert "read-only" not in tui._build_status_bar().model_section


def test_tui_config_command_displays_claude_md_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "CLAUDE.md").write_text("Claude project rule.\n", encoding="utf-8")
    out = io.StringIO()

    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        keys = iter(
            [
                *keys_from_text("/config"),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )
        tui = InlineTUI(
            config=Config(
                server_url=url,
                workspace=ws,
                project_agents_file=ws / "AGENTS.md",
                project_claude_file=ws / "CLAUDE.md",
            ),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (100, 30),
            clipboard_fn=lambda _t: None,
        )
        shown = record_panels(monkeypatch)
        tui.run()

        chat = shown[0][1]
        assert f"project instr: {ws / 'CLAUDE.md'}" in chat
        assert str(ws / "AGENTS.md") not in chat
        assert "user instr:    (none)" in chat
        assert "project .toml: (none)" in chat


def test_tui_context_full_tracks_tools_readonly_and_tools_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    out = io.StringIO()

    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        keys = iter(
            [
                *keys_from_text("/context full"),
                ("enter", ""),
                *keys_from_text("/readonly on"),
                ("enter", ""),
                *keys_from_text("/context full"),
                ("enter", ""),
                *keys_from_text("/tools off"),
                ("enter", ""),
                *keys_from_text("/context full"),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )
        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (120, 40),
            clipboard_fn=lambda _t: None,
        )
        shown = record_panels(monkeypatch)
        tui.run()

        assert all(title.startswith("Full Context (") for title, _body in shown)
        ctx_panels = [body for _title, body in shown]
        assert len(ctx_panels) == 3
        assert not any(e.kind == "context" for e in tui._chat_entries)

        default_panel, ro_panel, off_panel = ctx_panels
        assert "── Tools (10," in default_panel
        assert "• write_file (" in default_panel
        assert "• run_shell (" in default_panel
        assert default_panel.index("── Tools (10,") < default_panel.index(
            "── #0 [system (implicit)]"
        )

        assert "── Tools (7," in ro_panel
        assert "• write_file (" not in ro_panel
        assert "• run_shell (" not in ro_panel
        assert "• read_file (" in ro_panel

        assert "── Tools (" not in off_panel
        assert "tool defs" not in off_panel


def test_info_commands_open_a_panel_over_the_chat() -> None:
    from potagent.tools.spec import TodoItem

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        titles = [
            ("/config", "Config"),
            ("/props", "Model properties"),
            ("/tools", "Agent tools (enabled)"),
            ("/todo", "Todo (0/1 done)"),
            ("/thinking", "Thinking"),
            ("/context", "Context ("),
        ]
        queue: list[tuple[str, str]] = []
        for cmd, _title in titles:
            queue.extend([*keys_from_text(cmd), ("enter", ""), ("esc", "")])
        queue.append(("ctrl+d", ""))
        frames: list[list[str]] = []

        def next_key() -> tuple[str, str]:
            key = queue.pop(0) if queue else ("eof", "")
            if key[0] == "esc":
                # The panel is open: Esc is the key that closes it.
                assert tui._overlay is not None
                frames.append(list(tui._last_frame_plain))
            return key

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=client.detect_server(),
            models=client.list_models(),
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            key_reader=next_key,
            size_fn=lambda: (100, 30),
            clipboard_fn=lambda _t: None,
        )
        tui._todos.append(TodoItem("write the tests", "in_progress"))
        tui.run()

        assert len(frames) == len(titles)
        for frame, (_cmd, title) in zip(frames, titles, strict=True):
            assert any(f"╭─ {title}" in row for row in frame), title
        assert tui._overlay is None
        chat = "\n".join(entry.text for entry in tui._chat_entries)
        assert "Config directory" not in chat
        assert "write the tests" not in chat
        assert not any(entry.kind == "context" for entry in tui._chat_entries)
