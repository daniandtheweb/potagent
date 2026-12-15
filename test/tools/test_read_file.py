"""Tests for the read_file tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from potagent.images import ImageAttachment
from potagent.tools.files.read_file import MAX_BYTES, MAX_LINES
from potagent.tools.registry import build_default_registry
from potagent.tools.spec import ToolExecutionResult


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return workspace


def read(ws: Path, path: str, **args: object) -> ToolExecutionResult:
    registry = build_default_registry(ws, enable_web=False)
    return registry.execute("read_file", json.dumps({"path": path, **args}))


def test_whole_file_is_numbered_without_a_notice(ws: Path) -> None:
    (ws / "a.py").write_text("import os\n\nprint(os.sep)\n", encoding="utf-8")
    result = read(ws, "a.py")
    assert not result.is_error
    assert result.output == "1: import os\n2: \n3: print(os.sep)"


def test_last_line_without_newline_counts(ws: Path) -> None:
    (ws / "a.txt").write_text("one\ntwo", encoding="utf-8")
    assert read(ws, "a.txt").output == "1: one\n2: two"


def test_offset_and_limit(ws: Path) -> None:
    (ws / "a.txt").write_text("".join(f"line {i}\n" for i in range(1, 11)))

    middle = read(ws, "a.txt", offset=4, limit=3)
    assert middle.output == (
        "4: line 4\n5: line 5\n6: line 6\n"
        "[Showing lines 4-6 of 10. Use offset=7 to continue.]"
    )
    assert read(ws, "a.txt", offset=9).output == "9: line 9\n10: line 10"


def test_line_limit(ws: Path) -> None:
    total = MAX_LINES + 25
    (ws / "a.txt").write_text("".join(f"{i}\n" for i in range(1, total + 1)))

    first = read(ws, "a.txt")
    assert first.output.endswith(
        f"[Showing lines 1-{MAX_LINES} of {total}. "
        f"Use offset={MAX_LINES + 1} to continue.]"
    )
    # A larger limit is capped at the maximum
    assert read(ws, "a.txt", limit=MAX_LINES * 2).output == first.output

    rest = read(ws, "a.txt", offset=MAX_LINES + 1)
    assert rest.output.startswith(f"{MAX_LINES + 1}: {MAX_LINES + 1}\n")
    assert rest.output.endswith(f"{total}: {total}")


def test_byte_limit(ws: Path) -> None:
    line = "x" * 999
    (ws / "a.txt").write_text(f"{line}\n" * 100)
    output = read(ws, "a.txt").output
    shown = MAX_BYTES // 1000
    assert f"{shown}: {line}" in output
    assert f"{shown + 1}: " not in output
    assert output.endswith(
        f"[Showing lines 1-{shown} of 100. Use offset={shown + 1} to continue.]"
    )


def test_lines_split_on_newline_only(ws: Path) -> None:
    # Form feeds and lone carriage returns stay inside their line, as in
    # ripgrep and editors, so line numbers agree with grep's.
    (ws / "a.txt").write_bytes(b"one\x0ctwo\nthree\rfour\nMARK\n")
    assert read(ws, "a.txt").output == "1: one\x0ctwo\n2: three\rfour\n3: MARK"
    grep = build_default_registry(ws, enable_web=False).execute(
        "grep", json.dumps({"pattern": "MARK"})
    )
    assert grep.output.startswith("a.txt:3:")


def test_crlf_and_bom_are_not_shown(ws: Path) -> None:
    (ws / "a.txt").write_bytes(b"\xef\xbb\xbffirst\r\nsecond\r\n")
    assert read(ws, "a.txt").output == "1: first\n2: second"


def test_binary_files(ws: Path) -> None:
    (ws / "elf").write_bytes(b"\x7fELF\x02\x01\x01\x00\x00\x01\x02\x03")
    result = read(ws, "elf")
    assert result.is_error
    assert result.output == "Error: Cannot read binary file elf (12 bytes)"
    assert result.images == ()

    # A NUL byte anywhere is found, even past the first chunk and the page
    (ws / "late").write_bytes(b"text\n" * 2010 + b"\x00tail\n")
    assert "Cannot read binary file late" in read(ws, "late").output
    (ws / "after_page").write_bytes(b"text\n" * 4000 + b"\x00tail\n")
    assert "Cannot read binary file after_page" in read(ws, "after_page").output


def test_control_characters_are_text(ws: Path) -> None:
    (ws / "a.txt").write_bytes(b"\x1b[1mbold\x1b[0m\n")
    assert read(ws, "a.txt").output == "1: \x1b[1mbold\x1b[0m"


def test_invalid_utf8_is_shown_with_a_warning(ws: Path) -> None:
    (ws / "latin.txt").write_bytes("café\nline2\n".encode("latin-1"))
    output = read(ws, "latin.txt").output
    assert output.splitlines() == [
        "[latin.txt is not valid UTF-8: invalid bytes are shown as U+FFFD, "
        "and edit_file can't change this file.]",
        "1: caf\N{REPLACEMENT CHARACTER}",
        "2: line2",
    ]


def test_line_over_the_limit(ws: Path) -> None:
    (ws / "a.txt").write_text("y" * 200_000 + "\nshort\n")
    assert read(ws, "a.txt").output == (
        "[Line 1 is 195 KB, over the 50 KB limit. Use offset=2 to continue "
        "past it. To see part of it, use run_shell: "
        f"sed -n '1p' a.txt | head -c {MAX_BYTES}]"
    )
    assert read(ws, "a.txt", offset=2).output == "2: short"


def test_long_line_in_the_middle_ends_the_page(ws: Path) -> None:
    (ws / "a.txt").write_text("a\nb\n" + "y" * 60_000 + "\nc\n")
    assert read(ws, "a.txt").output == (
        "1: a\n2: b\n[Showing lines 1-2 of 4. Use offset=3 to continue.]"
    )
    assert "[Line 3 is 58 KB" in read(ws, "a.txt", offset=3).output


def test_bad_offsets_and_limits(ws: Path) -> None:
    (ws / "a.txt").write_text("one\ntwo\n")
    assert read(ws, "a.txt", offset=5).output == (
        "Error: offset 5 is beyond the end of a.txt (2 lines)"
    )
    assert read(ws, "a.txt", offset=0).output == (
        "Error: offset must be a positive integer, got 0"
    )
    assert read(ws, "a.txt", limit="many").output == (
        "Error: limit must be a positive integer, got 'many'"
    )
    # Numbers sent as strings are accepted
    assert read(ws, "a.txt", offset="2").output == "2: two"


def test_empty_file(ws: Path) -> None:
    (ws / "empty.txt").write_text("")
    assert read(ws, "empty.txt").output == "(empty file)"


def test_directory_and_missing_file(ws: Path) -> None:
    (ws / "src").mkdir()
    (ws / "src" / "config.py").write_text("")
    assert read(ws, "src").output == (
        "Error: src is a directory; use list_dir to list it."
    )
    missing = read(ws, "src/confg.py")
    assert missing.is_error
    assert "Did you mean: src/config.py?" in missing.output


def test_paths_outside_the_workspace(
    ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "outside.txt").write_text("out\n")
    assert read(ws, "../outside.txt").output == "1: out"

    home = tmp_path / "home"
    home.mkdir()
    (home / "notes.md").write_text("note\n")
    monkeypatch.setenv("HOME", str(home))
    assert read(ws, "~/notes.md").output == "1: note"


def test_images(ws: Path) -> None:
    png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
        + (640).to_bytes(4, "big")
        + (480).to_bytes(4, "big")
        + b"\x00" * 2000
    )
    # An image is recognized by its content, whatever its name
    (ws / "shot.dat").write_bytes(png)
    result = read(ws, "shot.dat", offset=5)
    assert not result.is_error
    assert result.output == "[image shot.dat: image/png, 640x480, 1 KB]"
    assert result.images == (ImageAttachment.from_bytes("image/png", png),)

    (ws / "pic.webp").write_bytes(b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"\x00" * 64)
    webp = read(ws, "pic.webp")
    assert webp.is_error
    assert webp.output == (
        "Error: Cannot read pic.webp: it is a WebP image, which llama.cpp "
        "can't read. Supported images are PNG, JPEG, GIF and BMP."
    )
