"""Tests for the edit_file tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from potagent.tools.registry import build_default_registry
from potagent.tools.spec import ToolExecutionResult

LQ, RQ = chr(0x2018), chr(0x2019)
BOM = chr(0xFEFF)


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return workspace


def edit(
    ws: Path, path: str, old: str, new: str, **args: object
) -> ToolExecutionResult:
    registry = build_default_registry(ws, enable_web=False)
    payload = {"path": path, "old_string": old, "new_string": new, **args}
    return registry.execute("edit_file", json.dumps(payload))


def test_edit_and_diff(ws: Path) -> None:
    (ws / "a.py").write_text("".join(f"line {i}\n" for i in range(1, 11)))
    result = edit(ws, "a.py", "line 5\n", "line five\nline 5b\n")
    assert not result.is_error
    assert result.output.splitlines() == [
        "Edited a.py (1 replacement)",
        "@@ -3,5 +3,6 @@",
        " line 3",
        " line 4",
        "-line 5",
        "+line five",
        "+line 5b",
        " line 6",
        " line 7",
    ]
    assert "line five\nline 5b\nline 6" in (ws / "a.py").read_text()


def test_must_be_unique_unless_replace_all(ws: Path) -> None:
    (ws / "a.txt").write_text("beta\nalpha\nbeta\n")
    result = edit(ws, "a.txt", "beta", "BETA")
    assert result.is_error
    assert "old_string matches 2 times in a.txt" in result.output
    result = edit(ws, "a.txt", "beta", "BETA", replace_all=True)
    assert result.output.startswith("Edited a.txt (2 replacements)")
    assert (ws / "a.txt").read_text() == "BETA\nalpha\nBETA\n"


def test_forgiving_matches_say_so(ws: Path) -> None:
    (ws / "a.py").write_text(f"msg = {LQ}hello{RQ}  \nprint(msg)\n")
    result = edit(ws, "a.py", "msg = 'hello'\nprint", "msg = 'hi'\nprint")
    assert result.output.startswith(
        "Edited a.py (1 replacement, matched ignoring trailing whitespace)"
    )
    assert (ws / "a.py").read_text() == "msg = 'hi'\nprint(msg)\n"


def test_line_numbers_from_read_file(ws: Path) -> None:
    (ws / "a.py").write_text("a = 1\nb = 2\nc = 3\n")
    result = edit(ws, "a.py", "2: b = 2\n3: c = 3", "2: b = 20\n3: c = 30")
    assert result.output.startswith(
        "Edited a.py (1 replacement, matched without the read_file line numbers)"
    )
    assert (ws / "a.py").read_text() == "a = 1\nb = 20\nc = 30\n"


def test_miss_hints(ws: Path) -> None:
    (ws / "a.py").write_text("class A:\n    def f(self):\n        return 1\n")
    result = edit(
        ws, "a.py", "def f(self):\n    return 1", "def f(self):\n    return 2"
    )
    assert result.is_error
    assert result.output == (
        "Error: Could not find old_string in a.py. It must match the file exactly, "
        "including indentation.\n\n"
        "The closest lines in the file:\n"
        "2:     def f(self):\n"
        "3:         return 1"
    )
    (ws / "b.py").write_text("total = compute_total(items)\n")
    again = edit(ws, "b.py", "total = sum(items)", "total = compute_total(items)")
    assert again.output.endswith("this edit may already be applied.")


def test_crlf_endings_are_kept(ws: Path) -> None:
    path = ws / "win.txt"
    path.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    assert not edit(ws, "win.txt", "two", "two\ntwo-b").is_error
    assert path.read_bytes() == b"one\r\ntwo\r\ntwo-b\r\nthree\r\n"
    # old_string spanning lines matches the CRLFs; "$1" and "\\1" are literal
    assert not edit(ws, "win.txt", "two\ntwo-b\n", "a$1\\1\n").is_error
    assert path.read_bytes() == b"one\r\na$1\\1\r\nthree\r\n"
    # CRLF sent by the model counts as a line break too
    assert not edit(ws, "win.txt", "one\r\na", "uno\r\nb").is_error
    assert path.read_bytes() == b"uno\r\nb$1\\1\r\nthree\r\n"


def test_mixed_endings_only_change_the_replaced_region(ws: Path) -> None:
    path = ws / "mixed.txt"
    path.write_bytes(b"one\ntwo\r\nthree\r\nfour\nfive\n")
    assert not edit(ws, "mixed.txt", "two\nthree", "X\nY").is_error
    assert path.read_bytes() == b"one\nX\r\nY\r\nfour\nfive\n"
    # A single line takes the file's usual ending (LF here)
    assert not edit(ws, "mixed.txt", "five", "5\n6").is_error
    assert path.read_bytes() == b"one\nX\r\nY\r\nfour\n5\n6\n"


def test_replace_all_in_a_crlf_file(ws: Path) -> None:
    path = ws / "many.txt"
    path.write_bytes(b"a\r\nb\r\na\r\nb\r\n")
    result = edit(ws, "many.txt", "a\nb", "c", replace_all=True)
    assert result.output.startswith("Edited many.txt (2 replacements)")
    assert path.read_bytes() == b"c\r\nc\r\n"


def test_bom_is_kept_and_not_shown(ws: Path) -> None:
    path = ws / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfx = 1\r\ny = 2\r\n")
    result = edit(ws, "bom.txt", "x = 1\ny = 2", "x = 10\ny = 20")
    assert BOM not in result.output
    assert "-x = 1" in result.output
    assert path.read_bytes() == b"\xef\xbb\xbfx = 10\r\ny = 20\r\n"


def test_diff_line_numbers_match_read_file(ws: Path) -> None:
    # A form feed or a lone CR stays inside its line, as in read_file
    (ws / "a.txt").write_bytes(b"a\x0cb\nc\rd\ne\n")
    result = edit(ws, "a.txt", "e", "E")
    assert "@@ -1,3 +1,3 @@" in result.output


def test_diff_is_cut_short(ws: Path) -> None:
    (ws / "a.txt").write_text("x\n")
    result = edit(ws, "a.txt", "x", "\n".join(f"new {i}" for i in range(100)))
    lines = result.output.splitlines()
    assert lines[-1] == "[Diff cut short. Use read_file to check the rest.]"
    # The header, 50 diff lines and the notice
    assert len(lines) == 1 + 50 + 1
    long = edit(ws, "a.txt", "new 0", "y" * 2000)
    assert "\n+" + "y" * 499 + " [...]\n" in long.output


def test_paths(ws: Path, tmp_path: Path) -> None:
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("x\n")
    missing = edit(ws, "src/ap.py", "x", "y")
    assert missing.is_error
    assert "app.py" in missing.output
    assert edit(ws, "src", "x", "y").output == (
        "Error: src is a directory; edit_file changes files."
    )
    outside = tmp_path / "other.txt"
    outside.write_text("x\n")
    result = edit(ws, "../other.txt", "x", "y")
    assert result.output.startswith(f"Edited {outside.resolve()} (1 replacement)")
    assert outside.read_text() == "y\n"


def test_errors(ws: Path) -> None:
    (ws / "a.txt").write_text(f"say {LQ}hi{RQ}\n")
    empty = edit(ws, "a.txt", "", "x")
    assert empty.output == (
        "Error: old_string must not be empty. Use write_file to create or "
        "overwrite a file."
    )
    same = edit(ws, "a.txt", "say", "say")
    assert same.output == (
        "Error: No changes to apply: old_string and new_string are identical."
    )
    # A forgiving match that would write back the same text
    unchanged = edit(ws, "a.txt", "say 'hi'", f"say {LQ}hi{RQ}")
    assert (
        unchanged.output
        == "Error: No changes to apply: the edit leaves a.txt unchanged."
    )

    (ws / "bin.dat").write_bytes(b"x\0y")
    assert (
        edit(ws, "bin.dat", "x", "z").output == "Error: Cannot edit binary file bin.dat"
    )
    (ws / "latin1.txt").write_bytes(b"caf\xe9\n")
    bad = edit(ws, "latin1.txt", "caf", "bar")
    assert bad.is_error
    assert "not valid UTF-8" in bad.output
    assert (ws / "latin1.txt").read_bytes() == b"caf\xe9\n"
