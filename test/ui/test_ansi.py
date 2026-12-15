"""Tests for ANSI text measurement, tab expansion, truncation, and wrapping."""

from __future__ import annotations

import io
import subprocess
from typing import Any

import pytest

from potagent.ui.ansi import (
    CYAN,
    RED,
    RESET,
    copy_to_clipboard,
    display_width,
    expand_tabs_ansi,
    overlay_cells,
    pad_display,
    strip_ansi,
    truncate_display,
    wrap_ansi_lines,
)


def test_expand_tabs_ansi_and_measurement() -> None:
    assert expand_tabs_ansi("a\tb") == "a   b"
    assert expand_tabs_ansi("\tindented\n\tline2") == "    indented\n    line2"

    styled = f"{CYAN}a\t{RED}b{RESET}"
    expanded = expand_tabs_ansi(styled)
    assert "\t" not in expanded
    assert strip_ansi(expanded) == "a   b"
    assert display_width(styled) == 5

    padded = pad_display("\thi", 10)
    assert display_width(padded) == 10
    assert padded == "    hi    "

    assert truncate_display("\thello world", 8) == "    hel…"
    trunc_ansi = truncate_display(f"{CYAN}\thello world{RESET}", 8)
    assert strip_ansi(trunc_ansi) == "    hel…"
    assert display_width(trunc_ansi) <= 8

    wrapped = wrap_ansi_lines([f"{CYAN}\talpha beta gamma{RESET}"], 10)
    assert wrapped == [
        f"{CYAN}    alpha{RESET}",
        f"{CYAN}beta gamma{RESET}",
    ]


def test_char_width_zero_for_non_spacing_marks_and_emoji_modifiers() -> None:
    from potagent.ui.ansi import char_width, display_width

    thai = "ที่นี่"  # two base consonants plus four non-spacing marks
    assert display_width(thai) == 2
    assert display_width("กั") == 1
    # Devanagari: virama is non-spacing, the vowel signs are spacing marks.
    assert display_width("नमस्ते") == 4
    # Emoji + skin-tone modifier, and emoji + variation selector.
    assert display_width(chr(0x1F44D) + chr(0x1F3FD)) == 2
    # The selector makes the narrow heart as wide as an emoji.
    assert display_width(chr(0x2764) + chr(0xFE0F)) == 2
    assert char_width(chr(0x20DD)) == 0  # enclosing circle

    # Ordinary text is unaffected.
    assert display_width("abc") == 3
    assert display_width("中文") == 4
    assert display_width("e" + chr(0x301)) == 1


def test_compact_formatters_round_cleanly_at_unit_boundaries() -> None:
    from potagent.ui.ansi import format_compact_tokens, format_elapsed

    assert format_elapsed(59.94) == "59.9s"
    assert format_elapsed(59.96) == "1m 0s"
    assert format_elapsed(60.0) == "1m 0s"
    assert format_elapsed(3599.6) == "1h 0m 0s"
    assert format_elapsed(-1.0) == "0.0s"

    assert format_compact_tokens(999) == "999"
    assert format_compact_tokens(1_000) == "1k"
    assert format_compact_tokens(12_400) == "12.4k"
    assert format_compact_tokens(999_949) == "999.9k"
    assert format_compact_tokens(999_950) == "1M"
    assert format_compact_tokens(999_999) == "1M"
    assert format_compact_tokens(1_250_000) == "1.2M"


def test_copy_to_clipboard_uses_pbcopy_on_darwin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from potagent.ui import ansi as ansi_mod

    monkeypatch.setattr(ansi_mod.sys, "platform", "darwin")
    monkeypatch.setattr(
        ansi_mod.shutil,
        "which",
        lambda name: "/usr/bin/pbcopy" if name == "pbcopy" else None,
    )

    calls: list[tuple[list[str], bytes | None]] = []

    def _fake_run(
        cmd: list[str],
        *,
        input: bytes | None = None,
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append((cmd, input))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ansi_mod.subprocess, "run", _fake_run)

    buf = io.StringIO()
    copy_to_clipboard("hello", buf)

    assert buf.getvalue() == "\033]52;c;aGVsbG8=\007"
    assert calls == [(["pbcopy"], b"hello")]


def test_emoji_made_wide_by_a_variation_selector_takes_two_cells() -> None:
    from potagent.ui.screen import render_full_screen
    from potagent.ui.selection import RowMeta, Selection

    # U+1F5C2 is narrow on its own; U+FE0F makes terminals draw it wide.
    heading = "\U0001f5c2\ufe0f Your Workspace"
    assert display_width("\U0001f5c2") == 1
    assert display_width(heading) == 2 + len(" Your Workspace")
    # A character that is wide already stays two cells.
    assert display_width("\u2b50\ufe0f") == 2
    assert all(display_width(ln) <= 6 for ln in wrap_ansi_lines([heading], 6))

    # Selected to the end of the row, it fills the row and no more: a cell
    # too many would wrap and push every row below it down by one.
    frame, _, _, _ = render_full_screen(
        [heading, "next"],
        ["prompt"],
        bottom_cursor_row=0,
        bottom_cursor_col=1,
        cols=30,
        rows=3,
        selection=Selection(0, 0, 1, 2),
        chat_meta=[RowMeta(), RowMeta()],
    )
    first_row = frame.split("\033[H", 1)[1].split("\n", 1)[0]
    assert display_width(first_row) == 30
    assert strip_ansi(first_row).count(" ") == 2 + (30 - display_width(heading))


def test_overlay_cells_replaces_the_columns_under_the_box() -> None:
    assert overlay_cells("abcdefghij", 3, "XY", 10) == f"abc{RESET}XY{RESET}fghij"
    # At either end of the row.
    assert overlay_cells("abcdefghij", 0, "XY", 10) == f"{RESET}XY{RESET}cdefghij"
    assert overlay_cells("abcdefghij", 8, "XY", 10) == f"abcdefgh{RESET}XY{RESET}"


def test_overlay_cells_pads_a_short_row_up_to_the_box() -> None:
    assert overlay_cells("ab", 4, "XY", 10) == f"ab  {RESET}XY{RESET}"
    assert overlay_cells("", 2, "XY", 10) == f"  {RESET}XY{RESET}"


def test_overlay_cells_continues_the_row_colour_after_the_box() -> None:
    line = f"{RED}abc{CYAN}defg{RESET}hij"
    out = overlay_cells(line, 2, "XY", 10)
    assert out == f"{RED}ab{RESET}XY{RESET}{RED}{CYAN}efg{RESET}hij"
    assert strip_ansi(out) == "abXYefghij"

    # A colour reset under the box means the rest of the row starts plain.
    out = overlay_cells(f"{RED}abc{RESET}defg", 2, "XY", 10)
    assert out == f"{RED}ab{RESET}XY{RESET}efg"


def test_overlay_cells_keeps_the_box_styling() -> None:
    box = f"{CYAN}│ hi │{RESET}"
    out = overlay_cells("abcdefghij", 2, box, 10)
    assert out == f"ab{RESET}{box}{RESET}ij"
    assert display_width(out) == 10


def test_overlay_cells_replaces_a_cut_wide_character_with_a_space() -> None:
    # 界 takes columns 1-2; the box starts at column 2.
    assert overlay_cells("a界b界c", 2, "XY", 10) == f"a {RESET}XY{RESET}界c"
    # 界 takes columns 2-3; the box ends at column 2.
    assert overlay_cells("ab界cd", 0, "XYZ", 10) == f"{RESET}XYZ{RESET} cd"


def test_overlay_cells_never_exceeds_cols() -> None:
    # The box is clipped at the right edge of the screen.
    out = overlay_cells("abcdefghij", 8, "XYZW", 10)
    assert strip_ansi(out) == "abcdefghXY"
    # So is a row that was already too wide, and a wide character that
    # would cross the edge is dropped.
    assert strip_ansi(overlay_cells("abcdefghijkl", 2, "XY", 10)) == "abXYefghij"
    out = overlay_cells("abcdefghi界", 2, "XY", 10)
    assert strip_ansi(out) == "abXYefghi"
    assert display_width(out) == 9
    # Also when the box cuts that character.
    assert display_width(overlay_cells("abcdefgh界", 0, "X" * 9, 10)) == 10


def test_overlay_cells_expands_tabs_first() -> None:
    assert strip_ansi(overlay_cells("a\tb", 2, "X", 10)) == "a X b"


def test_overlay_cells_keeps_zero_width_marks_with_their_cell() -> None:
    # The accent belongs to the "e" before it.
    accented = "ae\u0301bcd"
    assert strip_ansi(overlay_cells(accented, 1, "X", 10)) == "aXbcd"
    assert strip_ansi(overlay_cells(accented, 2, "X", 10)) == "ae\u0301Xcd"
