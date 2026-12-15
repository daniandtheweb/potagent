"""Tests for TUI live streaming, tool activity, compaction, and context views."""

from __future__ import annotations

import io
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from potagent.config import Config
from potagent.providers.events import StreamDone, TextDelta, ToolCallDelta
from potagent.providers.llamacpp.client import LlamaClient
from potagent.providers.types import ModelInfo
from potagent.tui.app import InlineTUI
from potagent.tui.completions import get_completions
from potagent.tui.view import expand_chat_lines
from potagent.ui.ansi import display_width, format_elapsed, strip_ansi
from potagent.ui.panels import render_code_block
from test.providers.llamacpp.test_client import _mock_server
from test.tui.helpers import keys_from_text, record_panels


def test_live_tg_updates_during_streaming() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            for idx in range(5):
                yield TextDelta(f"tok{idx} ")
                time.sleep(0.02)
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter([*keys_from_text("go"), ("enter", ""), ("ctrl+d", "")])

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (80, 24),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        assert tui.last_tok_per_sec is not None
        assert tui.last_tok_per_sec > 0
        assert "tg " in out.getvalue()


def test_code_block_follows_tail_while_streaming_and_unpins_on_wheel_up() -> None:
    lines_25 = "\n".join(f"line_{i:02d}" for i in range(25))
    rendered, _m, offset, max_scroll = render_code_block(
        lines_25,
        lang="python",
        width=60,
        scroll_offset=0,
        max_height=14,
        use_color=False,
        block_id="s:0",
        follow_tail=True,
    )
    assert offset == max_scroll == 11
    assert any("line_24" in ln for ln in rendered)

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        observed: dict[str, object] = {}

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            # First chunk populates >14 lines; draw triggers after 0.033s.
            yield TextDelta(
                "```python\n" + "\n".join(f"line_{i:02d}" for i in range(18)) + "\n"
            )
            time.sleep(0.05)
            yield TextDelta("line_18\n")
            time.sleep(0.05)
            observed["followed_line_18"] = any(
                "line_18" in ln for ln in tui._last_frame_plain
            )
            code_row = next(
                i for i, ln in enumerate(tui._last_frame_plain) if "line_18" in ln
            )
            # Manual wheel UP unpins follow-tail; wheel DOWN to bottom re-pins it.
            tui._handle_mouse(f"<64;10;{code_row + 1}M")
            observed["unpinned_offset"] = tui._code_scrolls.get("stream:c0")
            observed["unpinned_set"] = "stream:c0" in tui._code_unpinned
            yield TextDelta("line_19\nline_20\nline_21\n")
            time.sleep(0.05)
            observed["kept_offset_while_streaming"] = tui._code_scrolls.get("stream:c0")
            # Wheel back down past max_scroll -> re-pins follow-tail.
            tui._handle_mouse(f"<65;10;{code_row + 1}M")
            tui._handle_mouse(f"<65;10;{code_row + 1}M")
            observed["repinned"] = "stream:c0" not in tui._code_unpinned
            yield TextDelta("line_22\nline_23\nline_24\n```")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter([*keys_from_text("stream code"), ("enter", ""), ("ctrl+d", "")])

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (80, 28),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        assert observed["followed_line_18"] is True
        assert observed["unpinned_set"] is True
        assert observed["kept_offset_while_streaming"] == observed["unpinned_offset"]
        assert observed["repinned"] is True
        assert any("line_24" in ln for ln in tui._last_frame_plain)
        assert not any(k.startswith("stream:") for k in tui._code_scrolls)


def test_elapsed_time_and_live_activity_during_tool_streaming(
    tmp_path: object,
) -> None:
    from pathlib import Path

    assert format_elapsed(0.4) == "0.4s"
    assert format_elapsed(75.0) == "1m 15s"
    assert format_elapsed(3661.0) == "1h 1m 1s"

    ws = Path(str(tmp_path))
    many_lines = "\n".join(f"line_{i:02d}" for i in range(25))
    (ws / "note.txt").write_text(many_lines + "\n", encoding="utf-8")

    now_box = [100.0]
    calling_frame: list[str] = []
    running_frame: list[str] = []

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        seen: dict[str, str] = {}
        step = 0

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            nonlocal step
            step += 1
            if step == 1:
                now_box[0] = 100.5
                yield ToolCallDelta(
                    index=0,
                    id="tc1",
                    name="read_file",
                    arguments_delta='{"path":',
                )
                seen["calling_act"] = str(tui._active_activity or "")
                calling_frame.extend(tui._last_frame_plain)
                yield ToolCallDelta(
                    index=0,
                    id=None,
                    name=None,
                    arguments_delta=' "note.txt"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("Done.")
            now_box[0] = 103.5
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter([*keys_from_text("read note"), ("enter", ""), ("ctrl+d", "")])

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (90, 32),
            clipboard_fn=lambda _t: None,
            clock_fn=lambda: now_box[0],
        )

        orig_execute = tui._tools.execute

        def wrapped_execute(name: str, args_raw: str, **kwargs: Any) -> object:
            seen["running_act"] = str(tui._active_activity or "")
            running_frame.extend(tui._last_frame_plain)
            return orig_execute(name, args_raw, **kwargs)

        tui._tools.execute = wrapped_execute  # type: ignore[method-assign]
        tui.run()

        assert "Calling read_file" in seen["calling_act"]
        assert any("Calling read_file" in ln for ln in calling_frame)
        assert any("(streaming)" in ln for ln in calling_frame)
        assert any("path:" in ln for ln in calling_frame)
        assert not any('{"path":' in ln for ln in calling_frame)
        assert "Running read_file" in seen["running_act"]
        assert any("(running)" in ln for ln in running_frame)
        assert tui._active_activity is None
        assert any(ln.rstrip().endswith("3.5s") for ln in tui._last_frame_plain)
        # Scrollable tool panel retains full output and lets user scroll down.
        tool_bid = next(k for k in tui._code_contents if k.startswith("t"))
        assert "25: line_24" in tui._code_contents[tool_bid]
        assert tui._code_max_scrolls[tool_bid] > 0


def test_tui_live_todo_box_above_prompt_and_clear_command(
    tmp_path: object,
) -> None:
    import json
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()

    # /todo completion check.
    comps = get_completions(
        "/todo ",
        models=[ModelInfo(id="model-a")],
        router_mode=False,
    )
    assert [c.insert_text for c in comps] == ["/todo clear"]

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        step = 0
        mid_frame: list[str] = []

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            nonlocal step
            step += 1
            if step == 1:
                args1 = json.dumps(
                    {
                        "todos": [
                            {"content": "Step one", "status": "in_progress"},
                            {"content": "Step two", "status": "pending"},
                        ]
                    }
                )
                yield ToolCallDelta(
                    index=0, id="t1", name="todo_write", arguments_delta=args1
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            if step == 2:
                mid_frame.extend(tui._last_frame_plain)
                args2 = json.dumps(
                    {
                        "todos": [
                            {"content": "Step one", "status": "done"},
                            {"content": "Step two", "status": "done"},
                        ]
                    }
                )
                yield ToolCallDelta(
                    index=0, id="t2", name="todo_write", arguments_delta=args2
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("All steps done.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter(
            [
                *keys_from_text("run plan"),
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
        tui.run()

        # During step 1->2 execution, Tasks (0/2 done) was rendered right above Prompt.
        tasks_idx = next(
            i for i, ln in enumerate(mid_frame) if "Tasks (0/2 done)" in ln
        )
        prompt_idx = next(i for i, ln in enumerate(mid_frame) if "Prompt" in ln)
        assert tasks_idx < prompt_idx
        assert any("Step one" in ln for ln in mid_frame[tasks_idx:prompt_idx])
        assert any("Step two" in ln for ln in mid_frame[tasks_idx:prompt_idx])

        # After step 2 completes, final frame shows Tasks (2/2 done) above Prompt.
        end_frame = tui._last_frame_plain
        end_tasks_idx = next(
            i for i, ln in enumerate(end_frame) if "Tasks (2/2 done)" in ln
        )
        end_prompt_idx = next(i for i, ln in enumerate(end_frame) if "Prompt" in ln)
        assert end_tasks_idx < end_prompt_idx
        assert any("✓ Step two" in ln for ln in end_frame[end_tasks_idx:end_prompt_idx])

        # /todo clear empties both UI todos and tool registry todos.
        assert tui._handle_slash("/todo clear", lambda: ("eof", "")) is True
        assert tui._todos == []
        assert tui._tools.todos == []


def test_tui_compact_command(tmp_path: object) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    sessions_dir = Path(str(tmp_path)) / "sessions"
    ws.mkdir()

    comps = get_completions(
        "/comp",
        models=[ModelInfo(id="model-a")],
        router_mode=False,
    )
    assert any(c.insert_text == "/compact" for c in comps)

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        keys = iter(
            [
                *keys_from_text("hello world"),
                ("enter", ""),
                *keys_from_text("/compact focus on auth"),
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
            sessions_dir=sessions_dir,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        output = out.getvalue()
        assert "[compacted:" in output
        assert any(n.kind == "compaction" for n in tui._tree.nodes.values())
        assert "[Conversation Summary" in tui.messages[0]["content"]


def test_tui_updates_git_branch_when_llm_changes_branch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "-c", "init.defaultBranch=main", "init", str(repo)],
        check=True,
        capture_output=True,
    )

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        step = 0
        before_frame: list[str] = []
        mid_frame: list[str] = []

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            nonlocal step
            step += 1
            if step == 1:
                before_frame.extend(tui._last_frame_plain)
                yield ToolCallDelta(
                    index=0,
                    id="tc_git",
                    name="run_shell",
                    arguments_delta='{"command": "git checkout -b feat/llm-branch"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            mid_frame.extend(tui._last_frame_plain)
            yield TextDelta("Switched branch.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter(
            [
                *keys_from_text("switch branch"),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )

        tui = InlineTUI(
            config=Config(server_url=url, workspace=repo),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (100, 26),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        assert any("(git:main)" in ln for ln in before_frame[-2:])
        assert any("(git:feat/llm-branch)" in ln for ln in mid_frame[-2:])
        assert not any("(git:main)" in ln for ln in mid_frame[-2:])

        final_footer = tui._last_frame_plain[-2:]
        assert any("(git:feat/llm-branch)" in ln for ln in final_footer)
        assert any(
            "ctx " in ln and "%" in ln and ("░" in ln or "█" in ln)
            for ln in final_footer
        )

    # Verify non-git workspace omits git branch label in TUI footer.
    plain_ws = tmp_path / "plain"
    plain_ws.mkdir()
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        tui_plain = InlineTUI(
            config=Config(server_url=url, workspace=plain_ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            key_reader=lambda: ("ctrl+d", ""),
            size_fn=lambda: (100, 26),
            clipboard_fn=lambda _t: None,
        )
        tui_plain.run()
        assert not any("git:" in ln for ln in tui_plain._last_frame_plain[-2:])


def test_tui_compact_shows_context_panel_and_context_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    sessions_dir = tmp_path / "sessions"

    comps = get_completions(
        "/context ",
        models=[ModelInfo(id="model-a")],
        router_mode=False,
    )
    assert [c.insert_text for c in comps] == ["/context summary", "/context full"]

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        def fake_stream(msgs: list[dict[str, object]], **_kwargs: object) -> object:
            # Compaction call uses COMPACTION_SYSTEM_PROMPT.
            if msgs and "context compaction assistant" in str(
                msgs[0].get("content", "")
            ):
                yield TextDelta(
                    "## Goal & Constraints\nKeep auth safe\n## Next Steps\nVerify"
                )
            else:
                yield TextDelta("Hello back.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        queue: list[tuple[str, str]] = [
            *keys_from_text("hello world"),
            ("enter", ""),
            *keys_from_text("/compact focus on auth"),
            ("enter", ""),
        ]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                frame = tui._last_frame_plain
                assert any("[compacted:" in ln for ln in frame)
                assert any("▾ ◇ Compacted context" in ln for ln in frame)
                assert any("── Compacted Summary ──" in ln for ln in frame)
                assert any("Keep auth safe" in ln for ln in frame)
                assert any("[ Copy ]" in ln for ln in frame)
                hdr_row = next(
                    i for i, ln in enumerate(frame) if "▾ ◇ Compacted context" in ln
                )
                col1 = frame[hdr_row].index("Compacted context") + 1
                # Click to collapse, then inspect in next phase.
                queue.extend(
                    [
                        ("mouse", f"<0;{col1};{hdr_row + 1}M"),
                        ("mouse", f"<0;{col1};{hdr_row + 1}m"),
                    ]
                )
                return queue.pop(0)
            if phase == 1:
                phase = 2
                frame = tui._last_frame_plain
                assert any("▸ ◇ Compacted context" in ln for ln in frame)
                assert not any("Keep auth safe" in ln for ln in frame)
                c_row = next(
                    i for i, ln in enumerate(frame) if "▸ ◇ Compacted context" in ln
                )
                col1 = frame[c_row].index("Compacted context") + 1
                queue.extend(
                    [
                        # Click again to expand back.
                        ("mouse", f"<0;{col1};{c_row + 1}M"),
                        ("mouse", f"<0;{col1};{c_row + 1}m"),
                        *keys_from_text("/context"),
                        ("enter", ""),
                        *keys_from_text("/context summary"),
                        ("enter", ""),
                        *keys_from_text("/context full"),
                        ("enter", ""),
                        *keys_from_text("/context 1"),
                        ("enter", ""),
                        *keys_from_text("/context 99"),
                        ("enter", ""),
                        ("ctrl+d", ""),
                    ]
                )
                return queue.pop(0)
            return ("eof", "")

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            sessions_dir=sessions_dir,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (100, 32),
            clipboard_fn=lambda _t: None,
        )
        shown = record_panels(monkeypatch)
        tui.run()

        titles = [title for title, _body in shown]
        assert titles[0].startswith("Context (")
        assert titles[1] == "Compacted Summary"
        assert "Keep auth safe" in shown[1][1]
        assert titles[2].startswith("Full Context (")
        assert titles[3] == "Context Message #1"
        assert len(shown) == 4
        assert "out of range" in out.getvalue()


def test_tui_auto_compact_adds_expandable_context_panel(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "big.txt").write_text(
        "\n".join(f"line_{i:03d}_" + ("z" * 60) for i in range(60)) + "\n",
        encoding="utf-8",
    )

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        step = 0
        mid_frame: list[str] = []

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            nonlocal step
            step += 1
            if step == 1:
                yield ToolCallDelta(
                    index=0,
                    id="tc_big",
                    name="read_file",
                    arguments_delta='{"path": "big.txt"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            mid_frame.extend(tui._last_frame_plain)
            yield TextDelta("Done reading.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        queue: list[tuple[str, str]] = [
            *keys_from_text("inspect big.txt"),
            ("enter", ""),
        ]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                frame = tui._last_frame_plain
                assert any("[auto-compacted (" in ln for ln in frame)
                c_row = next(
                    i
                    for i, ln in enumerate(frame)
                    if "▸ ◇ Auto-compacted context" in ln
                )
                col1 = frame[c_row].index("Auto-compacted context") + 1
                queue.extend(
                    [
                        ("mouse", f"<0;{col1};{c_row + 1}M"),
                        ("mouse", f"<0;{col1};{c_row + 1}m"),
                    ]
                )
                return queue.pop(0)
            if phase == 1:
                phase = 2
                frame = tui._last_frame_plain
                assert any("▾ ◇ Auto-compacted context" in ln for ln in frame)
                assert any("── Messages in Context" in ln for ln in frame)
                return ("ctrl+d", "")
            return ("eof", "")

        tui = InlineTUI(
            config=Config(
                server_url=url,
                workspace=ws,
                auto_compact=True,
                compact_threshold=0.50,
            ),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=1000,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (100, 32),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        assert any("▸ ◇ Auto-compacted context" in ln for ln in mid_frame)


def test_tui_formats_streaming_tool_args_and_shell_output_live(
    tmp_path: Path,
) -> None:
    import json
    import sys

    ws = tmp_path / "ws"
    ws.mkdir()
    py = json.dumps(sys.executable)
    shell_script = (
        "import time; "
        "print('LIVE_' + 'ONE', flush=True); "
        "time.sleep(0.25); "
        "print('LIVE_' + 'TWO', flush=True)"
    )
    shell_args = json.dumps({"command": f"{py} -c {json.dumps(shell_script)}"})

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        step = 0
        streaming_frame: list[str] = []
        running_snapshots: list[list[str]] = []

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            nonlocal step
            step += 1
            if step == 1:
                yield ToolCallDelta(
                    index=0,
                    id="tc_write",
                    name="write_file",
                    arguments_delta='{"path": "demo.py", ',
                )
                time.sleep(0.05)
                yield ToolCallDelta(
                    index=0,
                    id=None,
                    name=None,
                    arguments_delta='"content": "def greet():\\n    return \\"hi\\"',
                )
                time.sleep(0.05)
                streaming_frame.extend(tui._last_frame_plain)
                yield ToolCallDelta(
                    index=0,
                    id=None,
                    name=None,
                    arguments_delta='"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            if step == 2:
                yield ToolCallDelta(
                    index=0,
                    id="tc_sh",
                    name="run_shell",
                    arguments_delta=shell_args,
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("All done.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter([*keys_from_text("write and run"), ("enter", ""), ("ctrl+d", "")])

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (90, 32),
            clipboard_fn=lambda _t: None,
        )
        orig_draw = tui._draw_footer

        def spy_draw() -> None:
            orig_draw()
            with tui._render_lock:
                if (
                    tui._active_tool_entry is not None
                    and tui._active_tool_entry.tool_status == "running"
                ):
                    running_snapshots.append(list(tui._last_frame_plain))

        tui._draw_footer = spy_draw  # type: ignore[method-assign]
        tui.run()

        assert any("(streaming)" in ln for ln in streaming_frame)
        assert any("path: demo.py" in ln for ln in streaming_frame)
        assert any("content:" in ln for ln in streaming_frame)
        assert any("def greet():" in ln for ln in streaming_frame)
        assert any('return "hi"' in ln for ln in streaming_frame)
        assert not any('{"path":' in ln for ln in streaming_frame)

        assert any(
            any("(running" in ln for ln in snap)
            and any("── output" in ln for ln in snap)
            and any("LIVE_ONE" in ln for ln in snap)
            and not any("LIVE_TWO" in ln for ln in snap)
            for snap in running_snapshots
        )
        assert any("LIVE_TWO" in ln for ln in tui._last_frame_plain)


def test_turn_stats_right_aligned_and_toggleable() -> None:
    with _mock_server("single") as (url, state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()

        tui = InlineTUI(
            config=Config(server_url=url, show_turn_stats=True),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            size_fn=lambda: (90, 24),
            clipboard_fn=lambda _t: None,
        )
        tui._run_stream_turn("hello", poll_stdin=False)

        stats_entries = [e for e in tui._chat_entries if e.kind == "stats"]
        assert len(stats_entries) == 1
        plain = strip_ansi(stats_entries[0].text)
        assert not plain.startswith("[")
        assert " · " in plain
        assert "30/16.4k" in plain
        assert "cached 12" in plain
        assert "pp 120.5" in plain

        lines, meta = expand_chat_lines(tui, 90)
        rendered_stats = [
            (ln, m)
            for ln, m in zip(lines, meta, strict=True)
            if "cached 12" in strip_ansi(ln)
        ]
        assert len(rendered_stats) == 1
        stat_line, stat_meta = rendered_stats[0]
        expected_pad = 90 - 2 - display_width(plain)
        assert stat_meta.min_col == expected_pad
        assert stat_line.startswith(" " * expected_pad)

        # When show_turn_stats=False, stats entry is omitted while footer updates.
        tui_hidden = InlineTUI(
            config=Config(server_url=url, show_turn_stats=False),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            size_fn=lambda: (90, 24),
            clipboard_fn=lambda _t: None,
        )
        tui_hidden._run_stream_turn("hello", poll_stdin=False)
        assert [e for e in tui_hidden._chat_entries if e.kind == "stats"] == []
        assert tui_hidden.last_total_tokens == 30
        assert tui_hidden.last_tok_per_sec == 55.25

        # The context meter follows the stream: each frame drawn while the
        # reply is generated shows the tokens counted up to then.
        state.sse_chunks = [
            {"choices": [{"delta": {}}], "prompt_progress": {"total": 40}},
            {
                "choices": [{"delta": {"content": "Hello "}}],
                "timings": {"cache_n": 12, "prompt_n": 28, "predicted_n": 1},
            },
            {
                "choices": [{"delta": {"content": "world!"}, "finish_reason": "stop"}],
                "timings": {"cache_n": 12, "prompt_n": 28, "predicted_n": 2},
            },
        ]
        seen_tokens: list[int] = []
        draw = tui_hidden._draw_footer
        tui_hidden._draw_footer = lambda: (  # type: ignore[method-assign]
            seen_tokens.append(tui_hidden.last_total_tokens),
            draw(),
        )[1]
        tui_hidden._run_stream_turn("again", poll_stdin=False)
        assert 41 in seen_tokens
        assert tui_hidden.last_total_tokens == 42


def test_run_server_call_runs_off_thread_and_esc_abandons_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from potagent.providers.types import LlamaError
    from potagent.tui import streaming as tui_streaming
    from potagent.tui.commands import handle_slash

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
        main = threading.current_thread()
        seen: list[threading.Thread] = []

        # Scripted key reader: the call runs inline on the calling thread.
        assert (
            tui._server_call(
                lambda: seen.append(threading.current_thread()) or 7, note="x"
            )
            == 7
        )
        assert seen == [main]

        # Real-terminal mode: the call runs on a worker thread.
        tui._poll_stdin = True
        monkeypatch.setattr(
            tui_streaming,
            "wait_for_worker",
            lambda _tui, thread, _cancel: thread.join(timeout=5.0),
        )
        seen.clear()
        assert (
            tui._server_call(
                lambda: seen.append(threading.current_thread()) or 8, note="x"
            )
            == 8
        )
        assert seen and seen[0] is not main
        assert tui._status_note is None

        def _boom() -> None:
            raise LlamaError("server said no")

        with pytest.raises(LlamaError, match="server said no"):
            tui._server_call(_boom, note="x")

        # Esc while the request hangs: stop waiting instead of freezing.
        release = threading.Event()

        def _press_esc(_tui: object, _thread: object, cancel: object) -> None:
            cancel.cancel()  # type: ignore[attr-defined]

        monkeypatch.setattr(tui_streaming, "wait_for_worker", _press_esc)
        with pytest.raises(tui_streaming.ServerCallCancelled):
            tui._server_call(lambda: release.wait(timeout=10.0), note="x")
        assert tui._status_note is None

        # A hung /props reports the cancellation instead of blocking the UI.
        client.get_model_props = (  # type: ignore[method-assign]
            lambda *_a, **_k: release.wait(timeout=10.0)
        )
        appended: list[str] = []
        tui._append_chat = lambda *lines: appended.extend(lines)  # type: ignore[method-assign]
        assert handle_slash(tui, "/props", lambda: ("eof", "")) is True
        assert any("request cancelled" in ln for ln in appended)
        release.set()
