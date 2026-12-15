"""Tests for the write_file tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from potagent.tools.registry import build_default_registry
from potagent.tools.spec import ToolExecutionResult


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return workspace


def write(ws: Path, path: str, content: object) -> ToolExecutionResult:
    registry = build_default_registry(ws, enable_web=False)
    return registry.execute(
        "write_file", json.dumps({"path": path, "content": content})
    )


def test_create_with_parent_folders(ws: Path) -> None:
    result = write(ws, "a/b/c.txt", "x\ny\n")
    assert result.output == "Created a/b/c.txt (2 lines, 4 bytes)"
    assert (ws / "a" / "b" / "c.txt").read_text() == "x\ny\n"


def test_overwrite_says_what_was_there(ws: Path) -> None:
    (ws / "a.txt").write_text("one\ntwo\nthree\n")
    result = write(ws, "a.txt", "only")
    assert result.output == "Overwrote a.txt (1 line, 4 bytes; it had 3 lines)"
    assert (ws / "a.txt").read_text() == "only"


def test_lines_are_counted_as_read_file_counts_them(ws: Path) -> None:
    assert write(ws, "ff.txt", "a\x0cb\nc\rd\n").output.startswith(
        "Created ff.txt (2 lines,"
    )
    assert write(ws, "empty.txt", "").output == "Created empty.txt (0 lines, 0 bytes)"
    # Bytes are counted in UTF-8
    assert write(ws, "u.txt", chr(0xE9)).output == "Created u.txt (1 line, 2 bytes)"


def test_content_is_written_as_given(ws: Path) -> None:
    # The old file's BOM and CRLF endings aren't kept: content is the whole file
    path = ws / "win.txt"
    path.write_bytes(b"\xef\xbb\xbfa\r\nb\r\n")
    write(ws, "win.txt", "a\nc\n")
    assert path.read_bytes() == b"a\nc\n"


def test_paths(ws: Path, tmp_path: Path) -> None:
    (ws / "dir").mkdir()
    assert write(ws, "dir", "x").output == "Error: dir is a directory."
    (ws / "file.txt").write_text("x")
    assert write(ws, "file.txt/sub/a.txt", "x").output == (
        "Error: Cannot create file.txt/sub/a.txt: file.txt is a file, not a folder."
    )
    outside = (tmp_path / "out" / "o.txt").resolve()
    result = write(ws, "../out/o.txt", "x")
    assert result.output == f"Created {outside} (1 line, 1 byte)"


def test_content_must_be_a_string(ws: Path) -> None:
    assert "- content: expected a string, got ['a', 'b']" in (
        write(ws, "a.txt", ["a", "b"]).output
    )
    assert not (ws / "a.txt").exists()
    # A number is taken as its text
    assert write(ws, "a.txt", 3).output == "Created a.txt (1 line, 1 byte)"
    assert (ws / "a.txt").read_text() == "3"
