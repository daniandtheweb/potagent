"""Tests for the prompt buffer: editing, wrapping, chips, and history."""

from __future__ import annotations

from potagent.ui.ansi import display_width
from potagent.ui.prompt import (
    PromptBuffer,
    expand_image_chips,
    image_chip,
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
    wide = PromptBuffer()
    wide.insert("\t".join(["word"] * 12))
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
