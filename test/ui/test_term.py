"""Tests for terminal ANSI, selection, input decoding, and screen layout helpers."""

from __future__ import annotations

import io
import os

import pytest

from potagent.ui.ansi import (
    CYAN,
    YELLOW,
    display_width,
    strip_ansi,
    truncate_display,
    wrap_ansi_lines,
)
from potagent.ui.input import (
    TerminalError,
    TTYKeyReader,
    _raw_input_mode,
    parse_sgr_mouse,
    read_key,
)
from potagent.ui.screen import render_full_screen
from potagent.ui.selection import (
    RowMeta,
    Selection,
    apply_selection_to_line,
    extract_selected_text,
    find_line_selection,
    find_word_span,
    slice_display_cols,
)


def test_mouse_parsing_selection_highlighting_and_extraction() -> None:
    assert parse_sgr_mouse("<0;5;3M") == ("press", 2, 4, False)
    assert parse_sgr_mouse("<40;12;6M") == ("drag", 5, 11, True)
    assert parse_sgr_mouse("<0;12;6m") == ("release", 5, 11, False)
    assert parse_sgr_mouse("<64;1;1M") == ("wheel_up", 0, 0, False)
    assert parse_sgr_mouse("<65;1;1M") == ("wheel_down", 0, 0, False)

    highlighted = apply_selection_to_line(
        "\033[36mhello\033[0m", cols=20, lo_col=2, hi_col=9
    )
    assert "\033[7m" in highlighted
    assert "\033[27m" in highlighted
    assert strip_ansi(highlighted) == "hello     "

    rows = [
        "alpha beta",
        "gamma delta",
        "epsilon zeta",
    ]
    stream_sel = Selection(0, 6, 2, 6)
    assert extract_selected_text(rows, stream_sel, cols=20) == (
        "beta\ngamma delta\nepsilon"
    )

    rect_sel = Selection(0, 0, 2, 4, rectangular=True)
    assert extract_selected_text(rows, rect_sel, cols=20) == "alpha\ngamma\nepsil"

    padded_rows = ["  alpha", "  beta"]
    gutter_sel = Selection(0, 0, 1, 6)
    assert (
        extract_selected_text(
            padded_rows,
            gutter_sel,
            cols=20,
            row_min_cols=[2, 2],
        )
        == "alpha\nbeta"
    )

    frame, _, _, _ = render_full_screen(
        ["  alpha"],
        ["prompt"],
        bottom_cursor_row=0,
        bottom_cursor_col=1,
        cols=20,
        rows=4,
        selection=Selection(0, 0, 0, 6),
        chat_meta=[RowMeta(min_col=2)],
    )
    first_row = frame.split("\033[H", 1)[1].split("\n", 1)[0]
    assert first_row.startswith("  \033[7malpha")


def test_word_and_line_selection_helpers_and_ansi_truncate() -> None:
    line = "  Hello world_2, value=3.14!"
    assert find_word_span(line, 0, min_col=2) is None
    assert find_word_span(line, 3, min_col=2) == (2, 6)
    assert find_word_span(line, 10, min_col=2) == (8, 14)

    sel = find_line_selection(line, row=1, cols=40, min_col=2)
    assert sel == Selection(1, 2, 1, 39)
    assert extract_selected_text(["", line], sel, cols=40, row_min_cols=[2, 2]) == (
        "Hello world_2, value=3.14!"
    )
    assert find_line_selection("     ", row=0, cols=40, min_col=2) is None

    styled = f"{CYAN}model-a{YELLOW} 100/200 ctx"
    cut = truncate_display(styled, 12)
    assert display_width(cut) <= 12
    assert cut.endswith("\033[0m")


def test_read_key_ctrl_escape_paste_and_utf8() -> None:
    r_fd, w_fd = os.pipe()
    try:
        resize_flag = [True]
        wake_flag = [True]
        assert read_key(r_fd, resize_flag=resize_flag) == ("resize", "")
        assert resize_flag == [False]
        assert read_key(r_fd, wake_flag=wake_flag) == ("tick", "")
        assert wake_flag == [False]

        # A wake that is asked again and again does not hold the input back.
        reader = TTYKeyReader(r_fd, wake_flag=wake_flag)
        os.write(w_fd, b"\x1b[<32;3;1M\x1b[<0;3;1m")
        seen: list[tuple[str, str]] = []
        for _ in range(3):
            wake_flag[0] = True
            seen.append(reader.read_next())
        assert seen == [("mouse", "<32;3;1M"), ("mouse", "<0;3;1m"), ("tick", "")]

        payload = (
            b"\r"
            b"\x03"
            b"\x1b[A"
            b"\x1b[5~"
            b"\x1bOH"
            b"\x1b[<0;5;3M"
            b"\x1b[200~hello\r\nworld\x1b[201~" + "€".encode()
        )
        os.write(w_fd, payload)
        events = [read_key(r_fd) for _ in range(8)]
        assert events == [
            ("enter", ""),
            ("ctrl+c", ""),
            ("up", ""),
            ("page_up", ""),
            ("home", ""),
            ("mouse", "<0;5;3M"),
            ("paste", "hello\nworld"),
            ("char", "€"),
        ]

        os.close(w_fd)
        w_fd = -1
        assert read_key(r_fd) == ("eof", "")
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_wrap_ansi_lines_word_boundaries_and_long_words() -> None:
    assert wrap_ansi_lines(["alpha beta gamma"], width=10) == [
        "alpha beta",
        "gamma",
    ]
    assert wrap_ansi_lines(["\033[36mhello world\033[0m"], width=8) == [
        "\033[36mhello\033[0m",
        "\033[36mworld\033[0m",
    ]
    assert wrap_ansi_lines(["hi superlongword"], width=8) == [
        "hi",
        "superlon",
        "gword",
    ]
    assert wrap_ansi_lines(["  superlongword"], width=8) == [
        "  superl",
        "ongword",
    ]


def test_read_key_unusual_escape_sequences_do_not_leak_characters() -> None:
    def _events(payload: bytes) -> list[tuple[str, str]]:
        r_fd, w_fd = os.pipe()
        try:
            # A sentinel "z" proves exactly the sequence itself was consumed.
            os.write(w_fd, payload + b"z")
            os.close(w_fd)
            out: list[tuple[str, str]] = []
            while (ev := read_key(r_fd)) != ("eof", ""):
                out.append(ev)
            return out
        finally:
            os.close(r_fd)

    sentinel = ("char", "z")
    # Alt+Up on terminals that prefix ESC (or Esc followed by an arrow).
    assert _events(b"\x1b\x1b[A") == [("up", ""), sentinel]
    # Alt + a non-ASCII character.
    assert _events(b"\x1b" + "é".encode()) == [("noop", ""), sentinel]
    assert _events(b"\x1b" + "😀".encode()) == [("noop", ""), sentinel]
    # Linux console F1.
    assert _events(b"\x1b[[A") == [("noop", ""), sentinel]
    # Unknown but well-formed sequences are still swallowed whole.
    assert _events(b"\x1b[1;5C") == [("noop", ""), sentinel]
    assert _events(b"\x1bOP") == [("noop", ""), sentinel]
    # Alt + plain letter stays a no-op and consumes only that letter.
    assert _events(b"\x1ba") == [("noop", ""), sentinel]


def test_selection_keeps_combining_marks_with_their_base_character() -> None:
    acute = chr(0x301)
    cafe = "cafe" + acute  # decomposed "café": 4 cells, 5 code points

    assert slice_display_cols(cafe, 0, 3) == cafe
    assert slice_display_cols(cafe, 3, 3) == "e" + acute
    assert slice_display_cols(cafe, 0, 2) == "caf"
    assert slice_display_cols(cafe + "!", 4, 4) == "!"
    assert slice_display_cols("e" + acute + "x", 0, 0) == "e" + acute
    assert slice_display_cols("a" + "e" + acute, 1, 5) == "e" + acute
    # A wide character is taken whole when either of its cells is selected.
    assert slice_display_cols("a中b", 2, 2) == "中"
    assert slice_display_cols("abc", 1, 1) == "b"
    assert slice_display_cols("abc", 5, 9) == ""

    assert extract_selected_text([cafe], Selection(0, 0, 0, 3), cols=20) == cafe
    thai = "ที่นี่"
    assert extract_selected_text([thai], Selection(0, 0, 0, 1), cols=20) == thai


def test_raw_input_mode_raises_terminal_error_on_non_tty() -> None:
    r_fd, w_fd = os.pipe()
    try:
        out = io.StringIO()
        with pytest.raises(TerminalError, match="TTY"), _raw_input_mode(r_fd, out):
            pass
    finally:
        os.close(w_fd)
        os.close(r_fd)


def test_tty_key_reader_coalesces_drag_bursts_and_polls() -> None:
    r_fd, w_fd = os.pipe()
    resize_flag = [False]
    wake_flag = [False]
    reader = TTYKeyReader(r_fd, resize_flag=resize_flag, wake_flag=wake_flag)
    try:
        assert reader.poll_next() is None

        # Pending resize / wake flags are observed as requested.
        resize_flag[0] = True
        assert reader.poll_next(check_wake=False) == ("resize", "")
        assert resize_flag == [False]

        wake_flag[0] = True
        assert reader.poll_next(check_wake=False) is None
        assert wake_flag == [True]
        assert reader.poll_next(check_wake=True) == ("tick", "")
        assert wake_flag == [False]

        # A burst of drag events coalesces to the latest coordinate while preserving
        # the trailing release event in lookahead.
        os.write(
            w_fd,
            b"\x1b[<32;1;1M\x1b[<32;4;2M\x1b[<32;12;6M\x1b[<0;12;6m",
        )
        assert reader.read_next() == ("mouse", "<32;12;6M")
        assert reader.has_pending() is True
        assert reader.read_next() == ("mouse", "<0;12;6m")
        assert reader.has_pending() is False

        # Alt-held drag transitions do not merge across modifier boundaries.
        os.write(
            w_fd,
            b"\x1b[<32;1;1M\x1b[<40;2;1M\x1b[<40;8;3M\x1b[<0;8;3m",
        )
        assert reader.poll_next() == ("mouse", "<32;1;1M")
        assert reader.poll_next() == ("mouse", "<40;8;3M")
        assert reader.poll_next() == ("mouse", "<0;8;3m")
        assert reader.poll_next() is None
    finally:
        os.close(w_fd)
        os.close(r_fd)
