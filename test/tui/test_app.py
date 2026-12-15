"""Tests for InlineTUI lifecycle, palette styling, and key loop."""

from __future__ import annotations

import io

from potagent.config import Config
from potagent.providers.events import StreamDone, TextDelta
from potagent.providers.llamacpp.client import LlamaClient
from potagent.tui.app import CTRL_C_EXIT_WINDOW, InlineTUI
from potagent.tui.view import (
    active_completions,
    expand_chat_lines,
    format_user_block,
    render_thinking_block,
)
from potagent.ui.ansi import (
    ASSISTANT_MARKER,
    ITALIC,
    USER_BG,
    USER_FG,
    USER_MARKER,
    display_width,
    strip_ansi,
)
from test.providers.llamacpp.test_client import _mock_server
from test.tui.helpers import keys_from_text


def test_inline_tui_user_style_copy_and_command_completion() -> None:
    with _mock_server("router") as (url, state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        copied: list[str] = []

        queue: list[tuple[str, str]] = [
            *keys_from_text("hello"),
            ("enter", ""),
        ]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                row_idx = next(
                    i
                    for i, line in enumerate(tui._last_frame_plain)
                    if f"{USER_MARKER} hello" in line
                )
                row1 = row_idx + 1
                queue.extend(
                    [
                        ("mouse", f"<0;1;{row1}M"),
                        ("mouse", f"<32;7;{row1}M"),
                        ("mouse", f"<0;7;{row1}m"),
                        ("mouse", f"<64;5;{row1}M"),
                        ("mouse", f"<65;5;{row1}M"),
                        # Test /mo + Enter -> opens /model picker; Esc closes
                        *keys_from_text("/mo"),
                        ("enter", ""),
                        ("esc", ""),
                        # Test /model gem + Tab + Enter -> starts async load
                        *keys_from_text("/model gem"),
                        ("tab", ""),
                        ("enter", ""),
                    ]
                )
                return queue.pop(0)
            if phase == 1:
                phase = 2
                assert tui._loading_done.wait(timeout=5.0)
                return ("tick", "")
            if phase == 2:
                phase = 3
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

        output = out.getvalue()
        assert "you >" not in output
        assert "[thinking]" not in output
        assert copied == [f"{USER_MARKER} hello"]
        assert "Copied 7 chars" in output
        assert "Select Model" in output
        assert "Let me think." in output
        assert "Hello world!" in output
        assert tui.messages == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "Hello world!"},
        ]
        target = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
        assert tui.active_model == target
        assert tui.n_ctx == 32768
        assert any(
            req[0] == "POST"
            and req[1] == "/models/load"
            and req[3] == {"model": target}
            for req in state.requests
        )

        # Verify colored user block styling puts USER_MARKER only on line 1.
        tui._use_color = True
        styled_rows = format_user_block(tui, "hello", cols=40)
        assert len(styled_rows) == 1
        assert USER_BG in styled_rows[0]
        assert USER_FG in styled_rows[0]
        assert USER_MARKER in styled_rows[0]
        assert strip_ansi(styled_rows[0]).rstrip() == f"{USER_MARKER} hello"
        assert display_width(styled_rows[0]) == 40

        multi_rows = format_user_block(tui, "line 1\nline 2", cols=40)
        assert len(multi_rows) == 2
        assert strip_ansi(multi_rows[0]).rstrip() == f"{USER_MARKER} line 1"
        assert strip_ansi(multi_rows[1]).rstrip() == "  line 2"
        assert all(display_width(r) == 40 for r in multi_rows)


def test_double_ctrl_c_to_exit() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        # First ctrl+c at t=1.0 -> prompt to press again.
        # Second ctrl+c at t=4.0 (> 1.5s) -> still running, resets window.
        # Third ctrl+c at t=4.5 (<= 1.5s) -> exits before reaching eof.
        times = iter([1.0, 4.0, 4.5])
        keys = iter(
            [
                ("ctrl+c", ""),
                ("ctrl+c", ""),
                ("ctrl+c", ""),
                *keys_from_text("should_not_run"),
                ("eof", ""),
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
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (80, 24),
            clipboard_fn=lambda _t: None,
            clock_fn=lambda: next(times),
        )
        tui.run()

        assert "Press Ctrl+C again to exit" in out.getvalue()
        assert tui._prompt.text == ""


def test_ctrl_c_notice_goes_away_after_the_window() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        inside = 1.0 + CTRL_C_EXIT_WINDOW / 2
        after = 1.0 + CTRL_C_EXIT_WINDOW * 2
        times = iter([1.0, inside, after, after + 0.5])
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
            clock_fn=lambda: next(times),
        )

        def press(kind: str) -> bool:
            return tui._process_key(kind, "", lambda: ("eof", ""), poll_stdin=False)

        assert press("ctrl+c")
        assert tui._hint_notice == "Press Ctrl+C again to exit"
        # A tick inside the window keeps the notice...
        assert press("tick")
        assert tui._hint_notice == "Press Ctrl+C again to exit"
        # ...and one after it takes the notice away and ends the window.
        assert press("tick")
        assert tui._hint_notice is None
        assert press("ctrl+c")
        assert tui._hint_notice == "Press Ctrl+C again to exit"


def test_assistant_markdown_table_renders_within_width() -> None:
    table_md = "\n".join(
        [
            "Features Included",
            "",
            "| Section | What It Tests |",
            "|---------|--------------|",
            "| Counter | Click handlers, state management, button interactions |",
            "| Form | Input validation, required fields, "
            "form submission with preventDefault() |",
            "| Progress Bar | CSS transitions, dynamic style updates |",
            "| Event Output | Timestamped logging panel, alert() dialogs |",
        ]
    )
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            yield TextDelta(table_md)
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        keys = iter([*keys_from_text("show table"), ("enter", ""), ("ctrl+d", "")])

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (64, 24),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        frame = tui._last_frame_plain
        assert any(ln.startswith("  ╭") and "┬" in ln for ln in frame)
        assert any(ln.startswith("  ├") and "┼" in ln for ln in frame)
        assert any(ln.startswith("  ╰") and "┴" in ln for ln in frame)
        assert any("Progress Bar" in ln for ln in frame)
        assert any("preventDefault()" in ln for ln in frame)
        assert all(len(ln) <= 64 for ln in frame)


def test_colors_use_terminal_palette_only(monkeypatch: object) -> None:
    import potagent.tui.app as tui_mod
    import potagent.ui.ansi as term_mod
    import potagent.ui.markdown as md

    assert USER_BG == "\033[48;5;237m"
    assert USER_FG == "\033[38;5;231m"
    for mod in (tui_mod, term_mod, md):
        for name, val in vars(mod).items():
            if name in ("USER_BG", "USER_FG"):
                continue
            if isinstance(val, str) and val.startswith("\033["):
                assert "\033[38;" not in val
                assert "\033[48;" not in val

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()

        class FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        monkeypatch.delenv("NO_COLOR", raising=False)  # type: ignore[attr-defined]
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=8192,
            out=FakeTTY(),
            key_reader=lambda: ("ctrl+d", ""),
        )
        assert tui._use_color is True
        user_lines = format_user_block(tui, "hello world", 40)
        assert USER_BG in user_lines[0]
        assert USER_FG in user_lines[0]
        assert USER_MARKER in user_lines[0]

        monkeypatch.setenv("NO_COLOR", "1")  # type: ignore[attr-defined]
        tui_no_color = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=8192,
            out=FakeTTY(),
            key_reader=lambda: ("ctrl+d", ""),
        )
        assert tui_no_color._use_color is False


def test_right_arrow_completes_at_eol_and_moves_cursor_mid_line() -> None:
    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="model-a",
            n_ctx=32768,
            out=io.StringIO(),
            size_fn=lambda: (100, 30),
            clipboard_fn=lambda _t: None,
        )

        # Typing "/mo" and pressing Right at EOL accepts "/model ".
        for kind, val in [*keys_from_text("/mo"), ("right", "")]:
            tui._process_key(kind, val, lambda: ("eof", ""), poll_stdin=False)
        assert tui._prompt.text == "/model "
        assert tui._prompt.cursor == len("/model ")

        # When cursor is not at EOL, Right moves cursor instead of completing;
        # pressing Right again once at EOL accepts the completion.
        tui._prompt.clear()
        for kind, val in [*keys_from_text("/mo"), ("left", ""), ("right", "")]:
            tui._process_key(kind, val, lambda: ("eof", ""), poll_stdin=False)
        assert tui._prompt.text == "/mo"
        assert tui._prompt.cursor == len("/mo")

        tui._process_key("right", "", lambda: ("eof", ""), poll_stdin=False)
        assert tui._prompt.text == "/model "
        assert tui._prompt.cursor == len("/model ")


def test_esc_hides_completions_until_the_prompt_changes() -> None:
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
            size_fn=lambda: (100, 30),
            clipboard_fn=lambda _t: None,
        )

        def press(kind: str, val: str = "") -> None:
            tui._process_key(kind, val, lambda: ("eof", ""), poll_stdin=False)

        for ch in "/t":
            press("char", ch)
        assert active_completions(tui)
        press("down")
        assert tui._completion_menu.index == 1

        # Esc hides the menu; Tab then does nothing to the prompt.
        press("esc")
        assert active_completions(tui) == []
        press("tab")
        assert tui._prompt.text == "/t"

        # Any edit brings the menu back with the first item highlighted.
        press("char", "o")
        items = active_completions(tui)
        assert items
        assert tui._completion_menu.index == 0
        press("tab")
        assert tui._prompt.text == items[0].insert_text + " "
        # The space after the command name brings up its arguments.
        assert active_completions(tui)


def test_enter_after_a_command_and_space_runs_it_bare() -> None:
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
            size_fn=lambda: (100, 30),
            clipboard_fn=lambda _t: None,
        )

        def press(kind: str, val: str = "") -> None:
            tui._process_key(kind, val, lambda: ("eof", ""), poll_stdin=False)

        # "/model " lists the models with none highlighted, and the prompt
        # shows the command's arguments after the cursor.
        for ch in "/mo":
            press("char", ch)
        press("tab")
        assert tui._prompt.text == "/model "
        items = active_completions(tui)
        assert items
        assert tui._completion_menu.selected(items) is None
        tui._draw_footer()
        assert any("/model [id|#]" in row for row in tui._last_frame_plain)

        # Right takes nothing; Enter runs /model bare, opening the picker.
        press("right")
        assert tui._prompt.text == "/model "
        frames: list[list[str]] = []

        def picker_key() -> tuple[str, str]:
            frames.append(list(tui._last_frame_plain))
            return ("esc", "")

        tui._process_key("enter", "", picker_key, poll_stdin=False)
        assert any("Select Model" in row for row in frames[0])
        assert tui.active_model == "model-a"

        # Down highlights the first model; typing an argument does too.
        for ch in "/model ":
            press("char", ch)
        press("down")
        assert tui._completion_menu.selected(active_completions(tui)) == 0
        press("char", "g")
        assert tui._completion_menu.selected(active_completions(tui)) == 0


def test_command_menu_is_drawn_over_the_chat_without_moving_it() -> None:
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
            size_fn=lambda: (100, 30),
            clipboard_fn=lambda _t: None,
        )
        for i in range(40):
            tui._append_chat(f"chat line {i}")
        tui._draw_footer()
        chat_height = tui._chat_height
        before = list(tui._last_frame_plain)

        tui._process_key("char", "/", lambda: ("eof", ""), poll_stdin=False)
        tui._draw_footer()
        frame = tui._last_frame_plain
        n_menu = len(active_completions(tui)[:6]) + 1

        # The chat keeps its height and its rows; the menu covers its
        # last rows, right above the prompt box.
        assert tui._chat_height == chat_height
        menu_top = chat_height - n_menu
        assert frame[:menu_top] == before[:menu_top]
        assert frame[menu_top] == "─" * 100
        assert frame[menu_top + 1].startswith(f" {USER_MARKER} /model")
        assert "╭" in frame[chat_height]
        # The cursor stays in the prompt, after the "/".
        assert tui.out.getvalue().endswith(f"\033[{chat_height + 2};4H\033[?2026l")
        # The menu rows can't be selected.
        assert tui._last_frame_meta[menu_top + 1].max_col == 0


def test_assistant_marker_appears_once_per_llm_turn() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        tui = InlineTUI(
            config=Config(server_url=url, collapse_thinking=True),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            size_fn=lambda: (80, 24),
            clipboard_fn=lambda _t: None,
        )

        # Turn 1: thinking + tool + multiline final answer -> ✦ on final answer only.
        tui._append_user("first")
        tui._append_thinking("internal thought", collapsed=True)
        t1 = tui._append_tool(
            name="read_file", args_raw='{"path": "a.py"}', status="ok"
        )
        t1.tool_output = "ok"
        tui._append_assistant("line one\nline two")

        # Turn 2: pre-tool assistant text + tool + final answer -> ✦ on final answer.
        tui._append_user("second")
        tui._append_assistant("checking")
        t2 = tui._append_tool(
            name="read_file", args_raw='{"path": "b.py"}', status="ok"
        )
        t2.tool_output = "ok"
        tui._append_assistant("alpha\nbeta")

        lines, _meta = expand_chat_lines(tui, 80)
        plain_lines = [strip_ansi(ln) for ln in lines]
        marked = [ln for ln in plain_lines if ln.startswith(f"{ASSISTANT_MARKER} ")]
        assert marked == [
            f"{ASSISTANT_MARKER} line one",
            f"{ASSISTANT_MARKER} alpha",
        ]
        assert "  Thinking..." in plain_lines
        assert "  checking" in plain_lines
        assert "  line two" in plain_lines
        assert "  beta" in plain_lines

        tui._use_color = True
        col_lines, _ = render_thinking_block(
            tui, "internal thought", 80, thinking_id=1, collapsed=True
        )
        exp_lines, _ = render_thinking_block(
            tui, "internal thought", 80, thinking_id=1, collapsed=False
        )
        assert ITALIC in col_lines[0]
        assert ITALIC in exp_lines[0]

        tui._use_color = False
        plain_exp, _ = render_thinking_block(
            tui, "internal thought", 80, thinking_id=1, collapsed=False
        )
        assert ITALIC not in plain_exp[0]


def test_enter_keeps_explicit_numeric_or_exact_argument() -> None:
    from potagent.ui.footer import CompletionItem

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
            size_fn=lambda: (100, 30),
            clipboard_fn=lambda _t: None,
        )

        def _submit(text: str, items: list[CompletionItem], idx: int = 0) -> str | None:
            tui._prompt.text = text
            tui._prompt.cursor = len(text)
            tui._completion_menu.index = idx
            return tui._resolve_submitted_text(items)

        def _item(text: str) -> CompletionItem:
            return CompletionItem(insert_text=text, label=text, detail="")

        # "2" is model #2, not the first model whose id contains "2".
        by_substr = [_item("/model alpha-2b")]
        assert _submit("/model 2", by_substr) == "/model 2"
        assert _submit("/unload #2", [_item("/unload alpha-2b")]) == "/unload #2"
        assert _submit("/tree 2", [_item("/tree 1"), _item("/tree 2")]) == "/tree 2"

        # An exactly typed id wins over a longer id highlighted by default...
        both = [_item("/model beta-2"), _item("/model beta")]
        assert _submit("/model beta", both) == "/model beta"
        # ...unless the user moved the highlight themselves.
        assert _submit("/model beta-2", both, idx=1) == "/model beta"

        # A partial argument still takes the highlighted completion.
        assert _submit("/model alp", by_substr) == "/model alpha-2b"
        assert _submit("/mod", [_item("/model")]) == "/model"


def test_lazy_bottom_up_viewport_renders_only_visible_tail(
    monkeypatch: object,
) -> None:
    import potagent.tui.view as tui_view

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
            size_fn=lambda: (80, 20),
            clipboard_fn=lambda _t: None,
        )
        for idx in range(40):
            tui._append_user(f"user prompt {idx}")
            tui._append_thinking(f"thought {idx}", collapsed=False)
            t_entry = tui._append_tool(
                name="read_file",
                args_raw=f'{{"path": "f{idx}.py"}}',
                status="ok",
                collapsed=True,
            )
            t_entry.tool_output = f"output {idx}"
            tui._append_assistant(f"reply {idx}\n```py\nx = {idx}\n```")

        rendered_entries: list[object] = []
        orig_render_entry = tui_view._render_chat_entry

        def spy_render_entry(
            t: InlineTUI, entry: object, cols: int, wrap_w: int
        ) -> tuple[list[str], list[object]]:
            rendered_entries.append(entry)
            return orig_render_entry(t, entry, cols, wrap_w)  # type: ignore[arg-type, return-value]

        monkeypatch.setattr(tui_view, "_render_chat_entry", spy_render_entry)  # type: ignore[attr-defined]

        # At scroll_offset == 0, only the bottom slice is rendered.
        tui._draw_footer()
        assert len(rendered_entries) < 15
        assert tui._chat_entries[0] not in rendered_entries
        assert any("reply 39" in ln for ln in tui._last_frame_plain)
        assert not any("reply 0" in ln for ln in tui._last_frame_plain)

        # Scrolling to the top renders entry 0 and clamps scroll_offset identically.
        rendered_entries.clear()
        tui._scroll_lines(10_000)
        tui._draw_footer()
        assert tui._chat_entries[0] in rendered_entries
        assert any("user prompt 0" in ln for ln in tui._last_frame_plain)
        full_lines, _ = expand_chat_lines(tui, 80)
        chat_h = next(
            i for i, ln in enumerate(tui._last_frame_plain) if ln.startswith("╭")
        )
        assert tui._scroll_offset == len(full_lines) - chat_h

        # While a reply is streamed, it carries the turn's ● marker.
        tui._append_assistant("final note")
        tui._scroll_offset = 0
        tui._streaming_text = "live reply"
        tui._draw_footer()
        assert any("  final note" in ln for ln in tui._last_frame_plain)
        assert any("● live reply" in ln for ln in tui._last_frame_plain)

        # Short-history padding clamps scroll_offset to 0.
        tui._streaming_text = ""
        tui._chat_entries.clear()
        tui._append_user("only one")
        tui._scroll_offset = 50
        tui._draw_footer()
        assert tui._scroll_offset == 0
        assert any("only one" in ln for ln in tui._last_frame_plain)


def test_scrolled_up_view_stays_put_while_reply_streams() -> None:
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
            size_fn=lambda: (80, 20),
            clipboard_fn=lambda _t: None,
        )
        for idx in range(30):
            tui._append_chat(f"history {idx}")
        tui._streaming_text = "\n\n".join(f"live {i}" for i in range(5))
        tui._draw_footer()

        # Scrolled up, new streamed rows and new entries leave the view alone.
        tui._scroll_lines(6)
        tui._draw_footer()
        chat_rows = tui._chat_height
        before = tui._last_frame_plain[:chat_rows]
        tui._streaming_text += "".join(f"\n\nlive {i}" for i in range(5, 12))
        tui._draw_footer()
        assert tui._last_frame_plain[:chat_rows] == before
        tui._append_assistant(tui._streaming_text)
        tui._streaming_text = ""
        tui._append_tool(name="read_file", args_raw="{}", status="running")
        tui._draw_footer()
        assert tui._last_frame_plain[:chat_rows] == before
        assert tui._scroll_offset > 6

        # Scrolling still moves from where the view is.
        tui._scroll_lines(-3)
        tui._draw_footer()
        assert tui._last_frame_plain[: chat_rows - 3] == before[3:]

        # At the live end, the view follows what is streamed.
        tui._handle_nav_key("ctrl+end")
        tui._streaming_text = "newest words"
        tui._draw_footer()
        assert tui._scroll_offset == 0
        assert any("newest words" in ln for ln in tui._last_frame_plain)


def test_finished_tool_output_shows_its_end_until_scrolled_up() -> None:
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
            size_fn=lambda: (80, 40),
            clipboard_fn=lambda _t: None,
        )
        entry = tui._append_tool(
            name="run_shell", args_raw="{}", status="ok", collapsed=False
        )
        entry.tool_output = "\n".join(f"out {i}" for i in range(60))

        tui._draw_footer()
        assert any("out 59" in ln for ln in tui._last_frame_plain)
        assert not any("out 0 " in ln for ln in tui._last_frame_plain)

        # Scrolled up by the user, the box stays where it was left.
        row = next(i for i, ln in enumerate(tui._last_frame_plain) if "out 59" in ln)
        assert tui._handle_mouse(f"<64;5;{row + 1}M")
        tui._draw_footer()
        assert not any("out 59" in ln for ln in tui._last_frame_plain)
        assert any("out 56" in ln for ln in tui._last_frame_plain)
