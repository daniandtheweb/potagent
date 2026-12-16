"""Tests for TUI mouse scroll chaining, toggles, and multi-click selection."""

from __future__ import annotations

import io

from potagent.config import Config
from potagent.providers.events import StreamDone, TextDelta, ToolCallDelta
from potagent.providers.llamacpp.client import LlamaClient
from potagent.tools.spec import TodoItem
from potagent.tui.app import InlineTUI
from potagent.tui.mouse import handle_mouse
from potagent.tui.overlays.base import InfoPanel
from potagent.ui.ansi import (
    CYAN,
    GREEN,
    MAGENTA,
    RED,
    YELLOW,
)
from potagent.ui.footer import render_context_bar
from test.providers.llamacpp.test_client import _mock_server
from test.tui.helpers import keys_from_text


def test_click_toggle_thinking_and_gutter_selection() -> None:
    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        copied: list[str] = []

        queue: list[tuple[str, str]] = [*keys_from_text("hello"), ("enter", "")]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                # Drag across assistant row from col 1 -> skips 2-col gutter
                a_idx = next(
                    i
                    for i, line in enumerate(tui._last_frame_plain)
                    if "Hello world!" in line
                )
                t_idx = next(
                    i
                    for i, line in enumerate(tui._last_frame_plain)
                    if "Let me think." in line
                )
                queue.extend(
                    [
                        ("mouse", f"<0;1;{a_idx + 1}M"),
                        ("mouse", f"<32;15;{a_idx + 1}M"),
                        ("mouse", f"<0;15;{a_idx + 1}m"),
                        # Plain click on thinking line collapses it to Thinking...
                        ("mouse", f"<0;4;{t_idx + 1}M"),
                        ("mouse", f"<0;4;{t_idx + 1}m"),
                    ]
                )
                return queue.pop(0)
            if phase == 1:
                phase = 2
                assert any("Thinking..." in ln for ln in tui._last_frame_plain)
                assert all("Let me think." not in ln for ln in tui._last_frame_plain)
                c_idx = next(
                    i
                    for i, line in enumerate(tui._last_frame_plain)
                    if "Thinking..." in line
                )
                # Clicking Thinking... expands it back
                queue.extend(
                    [
                        ("mouse", f"<0;4;{c_idx + 1}M"),
                        ("mouse", f"<0;4;{c_idx + 1}m"),
                    ]
                )
                return queue.pop(0)
            if phase == 2:
                phase = 3
                assert any("Let me think." in ln for ln in tui._last_frame_plain)
                return ("ctrl+d", "")
            return ("eof", "")

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="model-a",
            n_ctx=32768,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (100, 24),
            clipboard_fn=copied.append,
        )
        tui.run()
        assert copied == ["Hello world!"]


def test_double_and_triple_click_copy_word_and_full_line() -> None:
    with _mock_server("router") as (url, state):
        state.sse_chunks = [
            {
                "choices": [
                    {
                        "delta": {"content": "First sentence here. Second one!"},
                        "finish_reason": "stop",
                    }
                ]
            },
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 6,
                    "total_tokens": 11,
                },
                "timings": {
                    "prompt_per_second": 120.5,
                    "predicted_per_second": 55.25,
                },
            },
        ]
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        copied: list[str] = []

        # Single clock progression within MULTI_CLICK_WINDOW (0.45s) for 3 clicks.
        clock_val = [10.0]

        def clock() -> float:
            clock_val[0] += 0.1
            return clock_val[0]

        queue: list[tuple[str, str]] = [*keys_from_text("hi"), ("enter", "")]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                a_idx = next(
                    i
                    for i, ln in enumerate(tui._last_frame_plain)
                    if "First sentence here." in ln
                )
                row1 = a_idx + 1
                col1 = tui._last_frame_plain[a_idx].index("sentence") + 2
                # Click 1 + Click 2 (double-click word), then Click 3 (triple-click)
                queue.extend(
                    [
                        ("mouse", f"<0;{col1};{row1}M"),
                        ("mouse", f"<0;{col1};{row1}m"),
                        ("mouse", f"<0;{col1};{row1}M"),
                        ("mouse", f"<0;{col1};{row1}m"),
                        ("mouse", f"<0;{col1};{row1}M"),
                        ("mouse", f"<0;{col1};{row1}m"),
                        ("ctrl+d", ""),
                    ]
                )
                return queue.pop(0)
            return ("eof", "")

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="model-a",
            n_ctx=32768,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (100, 24),
            clipboard_fn=copied.append,
            clock_fn=clock,
        )
        tui.run()
        assert copied == ["sentence", "First sentence here. Second one!"]
        output = out.getvalue()
        assert "pp 120.5 tok/s" in output
        assert "tg 55.2 tok/s" in output or "tg 55.3 tok/s" in output

        tui._use_color = True
        status = tui._build_status_bar()
        assert CYAN in status.model_section
        assert MAGENTA in status.perf_section
        assert GREEN in status.perf_section
        assert status.used_tokens == 11
        assert status.n_ctx == 32768
        assert GREEN in render_context_bar(status.used_tokens, status.n_ctx)
        assert YELLOW in render_context_bar(24000, status.n_ctx)
        assert RED in render_context_bar(30000, status.n_ctx)


def test_code_block_independent_scroll_and_copy_button() -> None:
    raw_code = "\n".join(f"print({i})" for i in range(25))
    md_reply = f"Intro line.\n```python\n{raw_code}\n```\nOutro line."

    with _mock_server("router") as (url, state):
        state.sse_chunks = [
            {"choices": [{"delta": {"content": md_reply}, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 50,
                    "total_tokens": 60,
                },
            },
        ]
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        copied: list[str] = []

        queue: list[tuple[str, str]] = [*keys_from_text("code"), ("enter", "")]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                # Code block follows tail on first render -> print(24) visible.
                code_row = next(
                    i for i, ln in enumerate(tui._last_frame_plain) if "print(24)" in ln
                )
                assert any(v == 11 for v in tui._code_scrolls.values())
                btn_row = next(
                    i for i, ln in enumerate(tui._last_frame_plain) if "[ Copy ]" in ln
                )
                span = tui._last_frame_meta[btn_row].copy_span
                assert span is not None
                btn_col1 = span[0] + 2
                # Wheel up inside code block -> scrolls ONLY code block, not chat.
                queue.extend(
                    [
                        ("mouse", f"<64;10;{code_row + 1}M"),
                        ("mouse", f"<0;{btn_col1};{btn_row + 1}M"),
                        ("mouse", f"<0;{btn_col1};{btn_row + 1}m"),
                    ]
                )
                return queue.pop(0)
            if phase == 1:
                phase = 2
                assert tui._scroll_offset == 0
                assert any(v == 8 for v in tui._code_scrolls.values())
                assert any("print(8)" in ln for ln in tui._last_frame_plain)
                assert any("[ Copied! ]" in ln for ln in tui._last_frame_plain)
                # Wheel outside code block (on Intro line) keeps code scroll intact.
                intro_row = next(
                    i
                    for i, ln in enumerate(tui._last_frame_plain)
                    if "Intro line." in ln
                )
                queue.extend(
                    [
                        ("mouse", f"<64;5;{intro_row + 1}M"),
                        ("ctrl+d", ""),
                    ]
                )
                return queue.pop(0)
            return ("eof", "")

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="model-a",
            n_ctx=32768,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (90, 28),
            clipboard_fn=copied.append,
        )
        tui.run()
        assert copied == [raw_code]
        assert any(v == 8 for v in tui._code_scrolls.values())


def test_block_scroll_chains_to_main_ui_at_boundaries() -> None:
    intro = "\n".join(f"intro_{i:02d}" for i in range(15))
    raw_code = "\n".join(f"code_{i:02d}" for i in range(25))
    reply = f"{intro}\n```python\n{raw_code}\n```"

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            yield TextDelta(reply)
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        queue: list[tuple[str, str]] = [*keys_from_text("go"), ("enter", "")]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                # Block starts at max_scroll (11); wheel DOWN hits bottom -> main UI,
                # Wait: main UI starts at _scroll_offset == 0, so first scroll block
                # to top (0) via wheel UP, then wheel UP again chains to main UI!
                bid = next(k for k in tui._code_scrolls if k.endswith(":c0"))
                tui._code_scrolls[bid] = 0
                tui._draw_footer()
                block_row = next(
                    i for i, ln in enumerate(tui._last_frame_plain) if "code_00" in ln
                )
                assert tui._scroll_offset == 0
                queue.extend([("mouse", f"<64;10;{block_row + 1}M")])
                return queue.pop(0)
            if phase == 1:
                phase = 2
                # Block was at top (0) so wheel UP scrolled main UI up!
                assert tui._scroll_offset == 3
                bid = next(k for k in tui._code_scrolls if k.endswith(":c0"))
                assert tui._code_scrolls[bid] == 0
                # Put block at bottom (max_scroll) -> wheel DOWN chains to main UI.
                tui._code_scrolls[bid] = tui._code_max_scrolls[bid]
                tui._draw_footer()
                block_row = next(
                    i for i, ln in enumerate(tui._last_frame_plain) if "code_24" in ln
                )
                queue.extend([("mouse", f"<65;10;{block_row + 1}M"), ("ctrl+d", "")])
                return queue.pop(0)
            return ("eof", "")

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (80, 26),
            clipboard_fn=lambda _t: None,
        )
        tui.run()
        assert tui._scroll_offset == 0


def test_click_tool_name_toggles_compact_and_expanded(tmp_path: object) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path))
    (ws / "note.txt").write_text("hello toggle\nsecond line\n", encoding="utf-8")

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
                    id="tc1",
                    name="read_file",
                    arguments_delta='{"path": "note.txt"}',
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("Done.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        queue: list[tuple[str, str]] = [*keys_from_text("read"), ("enter", "")]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                assert any("path: note.txt" in ln for ln in tui._last_frame_plain)
                assert any("[ Copy ]" in ln for ln in tui._last_frame_plain)
                hdr_row = next(
                    i
                    for i, ln in enumerate(tui._last_frame_plain)
                    if "read_file" in ln and "▾" in ln
                )
                span = tui._last_frame_meta[hdr_row].tool_toggle_span
                assert span is not None
                click_col1 = tui._last_frame_plain[hdr_row].index("read_file") + 1
                assert span[0] <= click_col1 - 1 <= span[1]
                queue.extend(
                    [
                        ("mouse", f"<0;{click_col1};{hdr_row + 1}M"),
                        ("mouse", f"<0;{click_col1};{hdr_row + 1}m"),
                    ]
                )
                return queue.pop(0)
            if phase == 1:
                phase = 2
                frame = tui._last_frame_plain
                assert any("▸" in ln and "read_file" in ln for ln in frame)
                assert any('path="note.txt"' in ln for ln in frame)
                assert all("[ Copy ]" not in ln for ln in frame)
                assert all("path: note.txt" not in ln for ln in frame)
                c_row = next(
                    i for i, ln in enumerate(frame) if "▸" in ln and "read_file" in ln
                )
                click_col1 = frame[c_row].index("read_file") + 1
                queue.extend(
                    [
                        ("mouse", f"<0;{click_col1};{c_row + 1}M"),
                        ("mouse", f"<0;{click_col1};{c_row + 1}m"),
                    ]
                )
                return queue.pop(0)
            if phase == 2:
                phase = 3
                frame = tui._last_frame_plain
                assert any("path: note.txt" in ln for ln in frame)
                assert any("[ Copy ]" in ln for ln in frame)
                assert all("▸" not in ln for ln in frame)
                return ("ctrl+d", "")
            return ("eof", "")

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (84, 28),
            clipboard_fn=lambda _t: None,
        )
        tui.run()


def test_handle_mouse_ignores_invalid_and_unstarted_drag_release() -> None:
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
        assert handle_mouse(tui, "not-a-mouse-seq") is False
        assert handle_mouse(tui, "<32;5;5M") is False
        assert handle_mouse(tui, "<0;5;5m") is False


def test_dragging_a_selection_to_the_top_scrolls_and_keeps_selecting() -> None:
    from potagent.tui.mouse import autoscroll_selection

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        copied: list[str] = []
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=client.detect_server(),
            models=client.list_models(),
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            size_fn=lambda: (80, 20),
            clipboard_fn=copied.append,
        )
        tui._chat_entries.clear()
        tui._append_chat(*(f"line {i}" for i in range(60)))
        tui._draw_footer()
        chat_height = tui._chat_height
        start = next(i for i, ln in enumerate(tui._last_frame_plain) if "line 58" in ln)

        # Press on "line 58", then drag up to the first row of the chat.
        tui._handle_mouse(f"<0;3;{start + 1}M")
        tui._handle_mouse("<32;3;1M")
        tui._draw_footer()
        assert tui._scroll_offset > 0
        assert tui._wake_flag[0]

        # Held there, the mouse reports nothing: the ticks scroll further.
        for _ in range(10):
            tui._autoscrolled_at = 0.0
            assert autoscroll_selection(tui)
            tui._draw_footer()
        assert tui._scroll_offset > chat_height
        assert not any("line 58" in ln for ln in tui._last_frame_plain)
        # Every chat row on screen is selected by now.
        frame = tui.out.getvalue().rsplit("\033[H", 1)[1]  # type: ignore[attr-defined]
        assert all("\033[7m" in row for row in frame.split("\n")[:chat_height])

        top_line = tui._last_frame_plain[0].strip()
        tui._handle_mouse("<0;3;1m")
        lines = copied[-1].split("\n")
        assert len(lines) > chat_height
        assert lines[0] == top_line
        first = int(top_line.split()[1])
        assert lines[:-1] == [f"line {i}" for i in range(first, 58)]
        assert lines[-1] == "l"

        # Scrolling back down by dragging below the chat works the same way.
        before = tui._scroll_offset
        tui._handle_mouse(f"<0;3;{chat_height}M")
        tui._autoscrolled_at = 0.0
        tui._handle_mouse(f"<32;3;{chat_height + 2}M")
        tui._draw_footer()
        assert tui._scroll_offset < before

        # Without a held drag, a tick leaves the chat where it is.
        tui._handle_mouse(f"<0;3;{chat_height}m")
        tui._autoscrolled_at = 0.0
        assert not autoscroll_selection(tui)


def test_click_todo_top_toggles_collapsed() -> None:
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
        tui._todos = [
            TodoItem("Inspect repo", "done"),
            TodoItem("Build feature", "in_progress"),
            TodoItem("Write tests", "pending"),
            TodoItem("Run checks", "pending"),
        ]
        tui._draw_footer()

        expanded_chat_height = tui._chat_height
        top_row = next(
            i for i, ln in enumerate(tui._last_frame_plain) if "Tasks (1/4 done)" in ln
        )
        assert "▾" in tui._last_frame_plain[top_row]
        assert any("Write tests" in ln for ln in tui._last_frame_plain)

        # Clicking anywhere on the top border row (near the right edge) shrinks it.
        assert tui._handle_mouse(f"<0;75;{top_row + 1}M") is True
        assert tui._todos_collapsed is True
        tui._draw_footer()

        assert tui._chat_height > expanded_chat_height
        bar_row = next(
            i for i, ln in enumerate(tui._last_frame_plain) if "Tasks (1/4 done)" in ln
        )
        assert "▸" in tui._last_frame_plain[bar_row]
        assert "Build feature" in tui._last_frame_plain[bar_row]
        assert all("Write tests" not in ln for ln in tui._last_frame_plain)

        # Alt-click does not toggle.
        assert tui._handle_mouse(f"<8;75;{bar_row + 1}M") is True
        assert tui._todos_collapsed is True

        # Clicking while a modal overlay is open does not toggle.
        tui._overlay = InfoPanel("Info", "Overlay body", copied=lambda: False)
        tui._overlay_rect = (2, 5, 6, 40)
        assert tui._handle_mouse(f"<0;75;{bar_row + 1}M") is False
        assert tui._todos_collapsed is True
        tui._overlay = None
        tui._overlay_rect = None

        # Clicking anywhere on the compact bar expands it back.
        assert tui._handle_mouse(f"<0;75;{bar_row + 1}M") is True
        assert tui._todos_collapsed is False
        tui._draw_footer()

        assert tui._chat_height == expanded_chat_height
        assert any("Write tests" in ln for ln in tui._last_frame_plain)
