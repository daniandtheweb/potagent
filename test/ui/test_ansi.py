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
    pad_display,
    strip_ansi,
    truncate_ansi,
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
    trunc_ansi = truncate_ansi(f"{CYAN}\thello world{RESET}", 8)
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
    assert display_width(chr(0x2764) + chr(0xFE0F)) == 1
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
