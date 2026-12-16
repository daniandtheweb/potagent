"""Tests for the footer: todo list, command menu, prompt box, and status bar."""

from __future__ import annotations

from pathlib import Path

from potagent.paths import GitInfo
from potagent.tools.spec import TodoItem
from potagent.ui.ansi import (
    CYAN,
    GREEN,
    RED,
    RESET,
    YELLOW,
    display_width,
    strip_ansi,
)
from potagent.ui.footer import (
    StatusBar,
    format_workspace_status,
    render_context_bar,
    render_prompt_box,
    render_status_bar,
    render_todo_list,
)
from potagent.ui.prompt import PromptBuffer
from potagent.ui.selection import RowMeta


def test_render_todo_list_and_windowing() -> None:
    assert render_todo_list([], width=80, use_color=False) == ([], [])

    items = [
        TodoItem("Inspect workspace layout", "done"),
        TodoItem("Update tool implementations", "in_progress"),
        TodoItem("Add unit tests", "pending"),
        TodoItem("Fix lint warning", "failed"),
        TodoItem("Optional tweak", "skipped"),
    ]
    lines, metas = render_todo_list(
        items, width=64, max_visible=8, spinner_char="⠙", active=True, use_color=False
    )
    assert "▾" in lines[0]
    assert "Tasks (1/5 done)" in lines[0]
    assert metas[0] == RowMeta(todo_toggle_span=(0, 63))
    assert all(m.todo_toggle_span is None for m in metas[1:])
    joined = "\n".join(lines)
    assert "✓ Inspect workspace layout" in joined
    assert "⠙ Update tool implementations" in joined
    assert "○ Add unit tests" in joined
    assert "✗ Fix lint warning" in joined
    assert "- Optional tweak" in joined
    for line in lines:
        assert display_width(line) <= 64

    # Windowing centers around the in_progress item when list exceeds max_visible.
    many = [
        *[TodoItem(f"Done step {i}", "done") for i in range(1, 7)],
        TodoItem("Active step 7", "in_progress"),
        *[TodoItem(f"Pending step {i}", "pending") for i in range(8, 12)],
    ]
    win_lines, win_metas = render_todo_list(
        many, width=56, max_visible=5, active=False, use_color=False
    )
    win_txt = "\n".join(win_lines)
    assert "Tasks (6/11 done · 5/11 shown)" in win_lines[0]
    assert win_metas[0].todo_toggle_span == (0, 55)
    assert "▸ Active step 7" in win_txt
    for line in win_lines:
        assert display_width(line) <= 56

    # Todo items stay on one row each.
    lines, metas = render_todo_list(
        [TodoItem(content="step one\nsecond\tline", status="pending")],
        width=40,
        use_color=False,
    )
    assert len(lines) == 3
    assert len(metas) == 3
    assert all("\n" not in ln and display_width(ln) == 40 for ln in lines)
    assert "step one second line" in lines[1]


def test_render_todo_list_collapsed() -> None:
    items = [
        TodoItem("Inspect workspace layout", "done"),
        TodoItem("Update tool implementations", "in_progress"),
        TodoItem("Add unit tests", "pending"),
        TodoItem("Fix lint warning", "failed"),
        TodoItem("Optional tweak", "skipped"),
    ]
    lines, metas = render_todo_list(
        items,
        width=64,
        spinner_char="⠙",
        active=True,
        use_color=False,
        collapsed=True,
    )
    assert len(lines) == 1
    assert metas == [RowMeta(todo_toggle_span=(0, 63))]
    assert lines[0].startswith(" ▸ Tasks (1/5 done) · ⠙ Update tool implementations")
    assert display_width(lines[0]) <= 64

    idle_lines, _ = render_todo_list(
        items,
        width=64,
        active=False,
        use_color=False,
        collapsed=True,
    )
    assert idle_lines[0].startswith(
        " ▸ Tasks (1/5 done) · ▸ Update tool implementations"
    )

    # Falls back to first pending item when nothing is in_progress.
    pending_only = [
        TodoItem("Step one", "done"),
        TodoItem("Next pending\nitem", "pending"),
    ]
    p_lines, _ = render_todo_list(
        pending_only, width=64, use_color=False, collapsed=True
    )
    assert p_lines[0] == " ▸ Tasks (1/2 done) · ○ Next pending item"

    # When all tasks are finished, omits the trailing separator and task preview.
    finished = [
        TodoItem("Step one", "done"),
        TodoItem("Step two", "skipped"),
    ]
    f_lines, _ = render_todo_list(finished, width=64, use_color=False, collapsed=True)
    assert f_lines[0] == " ▸ Tasks (1/2 done)"
    assert "·" not in f_lines[0]

    # Narrow widths never overflow box_w.
    narrow_lines, narrow_metas = render_todo_list(
        items, width=20, active=True, use_color=False, collapsed=True
    )
    assert len(narrow_lines) == 1
    assert narrow_metas == [RowMeta(todo_toggle_span=(0, 19))]
    assert display_width(narrow_lines[0]) <= 20


def test_prompt_box_notice_cursor_and_width() -> None:
    buf = PromptBuffer()
    buf.insert("hello")
    for w in (36, 60, 80, 120):
        lines, c_row, c_col = render_prompt_box(
            buf, width=w, notice="tree:#2 • ↑4 (Ctrl+End)", use_color=False
        )
        assert len(lines) == 3
        assert (c_row, c_col) == (1, 3 + len("hello"))
        assert all(display_width(ln) == w for ln in lines)
        assert lines[0].endswith("╮")
        assert "tree:#2" in lines[0]


def test_prompt_box_draws_tabs_and_wide_characters() -> None:
    # A tab is drawn as a fixed four-cell gap that the cursor agrees with.
    buf = PromptBuffer()
    buf.insert("a\tb\tc")
    lines, _row, col = render_prompt_box(buf, width=30, use_color=False)
    assert all(display_width(ln) == 30 for ln in lines)
    assert "a    b    c" in lines[1]
    assert col == 3 + len("a    b    c")
    buf.move_left()
    buf.move_left()
    _lines, _row, col = render_prompt_box(buf, width=30, use_color=False)
    assert col == 3 + len("a    b")

    wide = PromptBuffer()
    wide.insert("\t".join(["word"] * 12))
    lines, _row, col = render_prompt_box(wide, width=30, use_color=False)
    assert all(display_width(ln) <= 30 for ln in lines)
    assert all("\x1b" not in ln and "\t" not in ln for ln in lines)
    assert col <= 30

    # A selector-widened emoji: the box keeps its width, the cursor follows.
    emoji = PromptBuffer()
    emoji.insert("\U0001f5c2\ufe0fab")
    lines, _row, col = render_prompt_box(emoji, width=30, use_color=False)
    assert all(display_width(ln) == 30 for ln in lines)
    assert col == 3 + 4


def test_prompt_box_draws_image_chip_as_label() -> None:
    buf = PromptBuffer()
    buf.insert_image(2)
    buf.insert(" what is this?")
    lines, _row, col = render_prompt_box(buf, width=60, use_color=False)
    assert any("[Image #2] what is this?" in line for line in lines)
    assert col == 3 + len("[Image #2] what is this?")
    assert all(display_width(line) <= 60 for line in lines)

    colored, _row, _col = render_prompt_box(buf, width=60, use_color=True)
    row = next(line for line in colored if "[Image #2]" in line)
    assert f"{CYAN}[Image #2]{RESET}" in row
    assert display_width(row) == 60


def test_render_context_bar_progress_states_and_colors() -> None:
    empty_bar = render_context_bar(0, 32768, use_color=False)
    assert "░░░░░░░░░░" in empty_bar
    assert "█" not in empty_bar
    assert "0%" in empty_bar
    assert "0/32,768" in empty_bar

    low_bar = render_context_bar(8192, 32768, use_color=True)
    assert GREEN in low_bar
    plain_low = strip_ansi(low_bar)
    assert "25%" in plain_low
    assert "█" in plain_low
    assert "░" in plain_low
    assert "8,192/32,768" in plain_low

    mid_bar = render_context_bar(22938, 32768, use_color=True)
    assert YELLOW in mid_bar
    assert "70%" in strip_ansi(mid_bar)

    high_bar = render_context_bar(27853, 32768, use_color=True)
    assert RED in high_bar
    assert "85%" in strip_ansi(high_bar)

    over_bar = render_context_bar(40000, 32768, use_color=True)
    assert RED in over_bar
    assert "██████████" in strip_ansi(over_bar)

    compact_bar = render_context_bar(8192, 32768, compact=True, use_color=False)
    assert "8.2k/32.8k" in compact_bar

    unknown_used = render_context_bar(1234, None, use_color=False)
    assert unknown_used == "ctx 1,234 tok"
    unknown_zero = render_context_bar(0, None, use_color=False)
    assert unknown_zero == "ctx —"


def test_status_bar_division_and_responsive_widths(tmp_path: Path) -> None:
    ws = tmp_path / "deep" / "workspace" / "potagent"
    ws.mkdir(parents=True)
    status = StatusBar(
        workspace=ws,
        git=GitInfo(is_repo=True, branch="feat/ui"),
        model_section="Qwen4-35B [router] • think:high",
        perf_section="pp 120.0 tok/s • tg 45.0 tok/s",
        used_tokens=16384,
        n_ctx=32768,
        compact_threshold=0.80,
    )

    for w in (36, 60, 80, 120):
        lines = render_status_bar(status, width=w, use_color=False)
        assert len(lines) == 2
        for ln in lines:
            assert display_width(ln) <= w
        row1, row2 = lines
        assert "│" in row1
        assert "│" in row2
        assert strip_ansi(row1).index("│") == strip_ansi(row2).index("│")
        assert "ctx " in row1
        assert "Qwen4-35B" in row2
        if w >= 60:
            assert "potagent" in row1
            assert "(git:feat/ui)" in row1
            assert "50%" in row1
            assert "pp 120.0 tok/s" in row2
        else:
            assert "pota" in row1
        if w >= 80:
            assert "tg 45.0 tok/s" in row2

    # Without perf_section, row 2 spans full width without a trailing divider.
    no_perf = StatusBar(
        workspace=ws,
        model_section="qwen-local [single] • think:on",
        perf_section="",
        used_tokens=0,
        n_ctx=16384,
    )
    lines_np = render_status_bar(no_perf, width=80, use_color=False)
    assert "(git:" not in lines_np[-2]
    assert "│" in lines_np[-2]
    assert "│" not in lines_np[-1]
    assert "qwen-local [single] • think:on" in lines_np[-1]

    # Non-git formatting helper omits git suffix.
    non_git_txt = format_workspace_status(ws, GitInfo(), max_width=40)
    assert "git:" not in non_git_txt
    assert "potagent" in non_git_txt
