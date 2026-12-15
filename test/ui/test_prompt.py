"""Tests for prompt buffer, context bar, workspace status, and prompt box."""

from __future__ import annotations

from pathlib import Path

from potagent.ui.ansi import (
    CYAN,
    GREEN,
    RED,
    RESET,
    YELLOW,
    display_width,
    strip_ansi,
)
from potagent.ui.prompt import (
    PromptBuffer,
    PromptFooter,
    expand_image_chips,
    format_workspace_status,
    image_chip,
    render_context_bar,
    render_prompt_block,
    split_image_chips,
)


def test_prompt_buffer_editing_history_and_wrapping() -> None:
    buf = PromptBuffer()
    buf.insert("hello world")
    buf.delete_word()
    assert buf.text == "hello "
    buf.insert("there\nnext line")
    assert buf.text == "hello there\nnext line"

    rows, c_row, c_col = buf.wrap_lines(6)
    assert rows == ["hello ", "there", "next ", "line"]
    assert c_row == 3
    assert c_col == 4

    # Cursor at boundary after space sits on the wrapped word's row, col 0.
    buf.cursor = len("hello there\nnext ")
    _, mid_row, mid_col = buf.wrap_lines(6)
    assert (mid_row, mid_col) == (3, 0)
    buf.move_end()

    # Words wider than max_width wrap cleanly onto a new row then hard-break.
    long_buf = PromptBuffer()
    long_buf.insert("hi superlongword")
    long_rows, lr_row, lr_col = long_buf.wrap_lines(8)
    assert long_rows == ["hi ", "superlon", "gword"]
    assert (lr_row, lr_col) == (2, 5)

    buf.move_home()
    assert buf.cursor == len("hello there\n")
    buf.move_end()
    assert buf.cursor == len(buf.text)

    history = ["first", "second"]
    asked: list[int] = []

    def entry(idx: int) -> str:
        asked.append(idx)
        return history[idx]

    buf.set_text("draft")
    buf.history_prev(len(history), entry)
    assert buf.text == "second"
    buf.history_prev(len(history), entry)
    assert buf.text == "first"
    buf.history_prev(len(history), entry)
    assert buf.text == "first"
    buf.history_next(len(history), entry)
    assert buf.text == "second"
    buf.history_next(len(history), entry)
    assert buf.text == "draft"
    assert buf.history_index is None
    # Only the entries shown are asked for
    assert asked == [1, 0, 0, 1]
    # Nothing to browse: the prompt stays as it is
    buf.history_prev(0, entry)
    assert buf.text == "draft"


def test_set_text_keeps_chips_and_ends_history_browsing() -> None:
    history = ["first", "second"]
    buf = PromptBuffer()
    buf.insert("draft")

    # Replacing the text while browsing history: Down must not swap it for
    # a history entry or the saved draft.
    buf.history_prev(len(history), history.__getitem__)
    assert buf.text == "second"
    buf.set_text("/model qwen ")
    buf.history_next(len(history), history.__getitem__)
    assert buf.text == "/model qwen "
    assert buf.cursor == len(buf.text)

    # Restored prompt text keeps its image chips, cursor at the end.
    restored = f"see {image_chip(2)} here"
    buf.set_text(restored)
    assert buf.text == restored
    assert buf.cursor == len(restored)
    assert split_image_chips(buf.text) == ["see ", 2, " here"]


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


def test_prompt_footer_division_and_responsive_widths(tmp_path: Path) -> None:
    ws = tmp_path / "deep" / "workspace" / "potagent"
    ws.mkdir(parents=True)
    buf = PromptBuffer()
    buf.insert("hello")

    footer = PromptFooter(
        workspace=ws,
        is_git_repo=True,
        git_branch="feat/ui",
        git_detached=False,
        model_section="Qwen4-35B [router] • think:high",
        perf_section="pp 120.0 tok/s • tg 45.0 tok/s",
        used_tokens=16384,
        n_ctx=32768,
        compact_threshold=0.80,
        notice="tree:#2 • ↑4 (Ctrl+End)",
    )

    for w in (36, 60, 80, 120):
        lines, c_row, c_col = render_prompt_block(
            buf,
            width=w,
            footer=footer,
            use_color=False,
        )
        assert c_row == 1
        assert c_col >= 3
        for ln in lines:
            assert display_width(ln) <= w
        assert lines[0].endswith("╮")
        row1, row2 = lines[-2], lines[-1]
        assert "│" in row1
        assert "│" in row2
        assert strip_ansi(row1).index("│") == strip_ansi(row2).index("│")
        assert "ctx " in row1
        assert "Qwen4-35B" in row2
        if w >= 60:
            assert "tree:#2" in lines[0]
            assert "potagent" in row1
            assert "(git:feat/ui)" in row1
            assert "50%" in row1
            assert "pp 120.0 tok/s" in row2
        else:
            assert "pota" in row1
        if w >= 80:
            assert "tg 45.0 tok/s" in row2

    # Without perf_section, row 2 spans full width without a trailing divider.
    no_perf_footer = PromptFooter(
        workspace=ws,
        is_git_repo=False,
        model_section="qwen-local [single] • think:on",
        perf_section="",
        used_tokens=0,
        n_ctx=16384,
    )
    lines_np, _, _ = render_prompt_block(
        buf, width=80, footer=no_perf_footer, use_color=False
    )
    assert "(git:" not in lines_np[-2]
    assert "│" in lines_np[-2]
    assert "│" not in lines_np[-1]
    assert "qwen-local [single] • think:on" in lines_np[-1]

    # Non-git formatting helper omits git suffix.
    non_git_txt = format_workspace_status(ws, is_git_repo=False, max_width=40)
    assert "git:" not in non_git_txt
    assert "potagent" in non_git_txt


def test_prompt_keeps_tabs_and_drops_other_control_characters() -> None:
    from potagent.ui.prompt import sanitize_prompt_text

    assert sanitize_prompt_text("a\tb\r\nc\rd") == "a\tb\nc\nd"
    assert sanitize_prompt_text("a\x1b[31mred\x00\x07\x7f\x85z") == "a[31mredz"
    assert sanitize_prompt_text("héllo 中文 😀") == "héllo 中文 😀"

    # The tab stays in the buffer (and so in what is sent to the model)...
    buf = PromptBuffer()
    buf.insert("a\tb\tc")
    assert buf.text == "a\tb\tc"
    assert buf.cursor == 5
    # ...and is drawn as a fixed four-cell gap that the cursor agrees with.
    lines, _row, col = render_prompt_block(buf, width=30, use_color=False)
    assert all(display_width(ln) == 30 for ln in lines[:3])
    assert "a    b    c" in lines[1]
    assert col == 3 + len("a    b    c")
    buf.move_left()
    buf.move_left()
    _lines, _row, col = render_prompt_block(buf, width=30, use_color=False)
    assert col == 3 + len("a    b")

    wide = PromptBuffer()
    wide.insert("\t".join(["word"] * 12))
    lines, _row, col = render_prompt_block(wide, width=30, use_color=False)
    assert all(display_width(ln) <= 30 for ln in lines)
    assert all("\x1b" not in ln and "\t" not in ln for ln in lines)
    assert col <= 30
    rows, _r, _c = wide.wrap_lines(25)
    assert "".join(rows) == wide.text


def test_prompt_wrap_space_at_boundary_hangs_off_the_row() -> None:
    # The space reaching past a full row stays on it, in the cursor column,
    # so the next word starts flush left.
    buf = PromptBuffer()
    buf.insert("hello world")
    rows, c_row, c_col = buf.wrap_lines(5)
    assert rows == ["hello ", "world"]
    assert (c_row, c_col) == (1, 5)

    # A trailing space typed exactly at the wrap moves the cursor to a new row.
    tail = PromptBuffer()
    tail.insert("hello ")
    rows, c_row, c_col = tail.wrap_lines(5)
    assert rows == ["hello ", ""]
    assert (c_row, c_col) == (1, 0)

    # More spaces than the row has room for carry on to the next row.
    fit = PromptBuffer()
    fit.insert("abcd   ef")
    assert fit.wrap_lines(5)[0] == ["abcd  ", " ef"]


def test_prompt_cursor_has_its_own_cell_in_every_run_of_spaces() -> None:
    buf = PromptBuffer()
    buf.insert("hello      world")
    rows, _row, _col = buf.wrap_lines(6)
    assert "".join(rows) == buf.text

    cells = set()
    for cursor in range(len(buf.text) + 1):
        buf.cursor = cursor
        _rows, row, col = buf.wrap_lines(6)
        assert col <= 6
        cells.add((row, col))
    assert len(cells) == len(buf.text) + 1


def test_prompt_counts_selector_widened_emoji_as_two_cells() -> None:
    # U+1F5C2 is narrow on its own; U+FE0F makes terminals draw it wide.
    buf = PromptBuffer()
    buf.insert("\U0001f5c2\ufe0fab")
    rows, c_row, c_col = buf.wrap_lines(20)
    assert rows == ["\U0001f5c2\ufe0fab"]
    assert (c_row, c_col) == (0, 4)

    # The box keeps its width and the cursor sits after the text.
    lines, _row, col = render_prompt_block(buf, width=30, use_color=False)
    assert all(display_width(ln) == 30 for ln in lines[:3])
    assert col == 3 + 4

    # Wrapping counts it as two cells too: no row gets wider than the limit.
    buf.insert(" " + "\U0001f5c2\ufe0f" * 6)
    rows, _r, _c = buf.wrap_lines(8)
    assert all(display_width(row) <= 8 for row in rows)

    # A word too long for a row breaks before the emoji, not inside it.
    split = PromptBuffer()
    split.insert("abc\U0001f5c2\ufe0fd")
    assert split.wrap_lines(4)[0] == ["abc", "\U0001f5c2\ufe0fd"]


def test_image_chip_is_one_object_in_the_prompt() -> None:
    buf = PromptBuffer()
    buf.insert("see ")
    buf.insert_image(1)
    buf.insert(" now")
    assert expand_image_chips(buf.text) == "see [Image #1] now"
    assert split_image_chips(buf.text) == ["see ", 1, " now"]
    assert len(buf.text) == len("see  now") + 1

    # The cursor steps over the chip and Backspace removes it whole.
    rows, _row, col = buf.wrap_lines(40)
    assert expand_image_chips(rows[0]) == "see [Image #1] now"
    assert col == len("see [Image #1] now")
    for _ in range(4):
        buf.move_left()
    assert buf.wrap_lines(40)[2] == len("see [Image #1]")
    buf.move_left()
    assert buf.wrap_lines(40)[2] == len("see ")
    buf.move_right()
    buf.backspace()
    assert buf.text == "see  now"

    # A chip is as wide as its label and never split across rows.
    wide = PromptBuffer()
    wide.insert("abc ")
    wide.insert_image(12)
    rows, c_row, c_col = wide.wrap_lines(12)
    assert [expand_image_chips(r) for r in rows] == ["abc ", "[Image #12]"]
    assert (c_row, c_col) == (1, 11)

    # Typed or pasted text cannot forge a chip; a typed label stays text.
    forged = PromptBuffer()
    forged.insert(f"x{image_chip(3)}y [Image #3]")
    assert forged.text == "xy [Image #3]"
    assert split_image_chips(forged.text) == ["xy [Image #3]"]


def test_prompt_block_draws_image_chip_as_label() -> None:
    buf = PromptBuffer()
    buf.insert_image(2)
    buf.insert(" what is this?")
    lines, _row, col = render_prompt_block(buf, width=60, use_color=False)
    assert any("[Image #2] what is this?" in line for line in lines)
    assert col == 3 + len("[Image #2] what is this?")
    assert all(display_width(line) <= 60 for line in lines)

    colored, _row, _col = render_prompt_block(buf, width=60, use_color=True)
    row = next(line for line in colored if "[Image #2]" in line)
    assert f"{CYAN}[Image #2]{RESET}" in row
    assert display_width(row) == 60
