"""Tests for workspace filesystem tools (list_dir, write_file, edit_file)."""

from __future__ import annotations

import json
from pathlib import Path

from potagent.tools.registry import build_default_registry


def test_list_write_edit_and_workspace_sandbox(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret", encoding="utf-8")

    reg = build_default_registry(ws)

    w_res = reg.execute(
        "write_file",
        '{"path": "sub/hello.txt", "content": "alpha\\nbeta\\nbeta\\ngamma\\n"}',
    )
    assert not w_res.is_error
    assert "sub/hello.txt" in w_res.output

    ls_res = reg.execute("list_dir", '{"path": "."}')
    assert not ls_res.is_error
    assert "sub/" in ls_res.output

    # Ambiguous edit_file rejected unless replace_all=True
    amb = reg.execute(
        "edit_file",
        '{"path": "sub/hello.txt", "old_text": "beta", "new_text": "BETA"}',
    )
    assert amb.is_error
    assert "matched 2 times" in amb.output

    ed_res = reg.execute(
        "edit_file",
        '{"path": "sub/hello.txt", "old_text": "beta", '
        '"new_text": "BETA", "replace_all": true}',
    )
    assert not ed_res.is_error
    assert "2 replacement" in ed_res.output
    assert "--- a/sub/hello.txt" in ed_res.output
    assert "+BETA" in ed_res.output
    assert (ws / "sub" / "hello.txt").read_text(encoding="utf-8") == (
        "alpha\nBETA\nBETA\ngamma\n"
    )

    # Workspace escape blocked
    esc = reg.execute("write_file", '{"path": "../secret.txt", "content": "x"}')
    assert esc.is_error
    assert "escapes workspace" in esc.output


def test_edit_file_diff_noop_crlf_and_close_match(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    reg = build_default_registry(ws)

    crlf_file = ws / "win.txt"
    crlf_file.write_bytes(b"first_line\r\nsecond_line_alpha\r\nthird_line\r\n")

    # No-op rejected cleanly.
    noop = reg.execute(
        "edit_file",
        json.dumps(
            {
                "path": "win.txt",
                "old_text": "first_line",
                "new_text": "first_line",
            }
        ),
    )
    assert noop.is_error
    assert "identical" in noop.output

    # CRLF file accepts LF old_text/new_text and preserves \r\n endings on disk.
    ok = reg.execute(
        "edit_file",
        json.dumps(
            {
                "path": "win.txt",
                "old_text": "first_line\nsecond_line_alpha",
                "new_text": "first_line\nsecond_line_beta",
            }
        ),
    )
    assert not ok.is_error
    assert "--- a/win.txt" in ok.output
    assert "+second_line_beta" in ok.output
    assert crlf_file.read_bytes() == (
        b"first_line\r\nsecond_line_beta\r\nthird_line\r\n"
    )

    # Mismatch suggests closest line number.
    miss = reg.execute(
        "edit_file",
        json.dumps(
            {
                "path": "win.txt",
                "old_text": "second_line_bta",
                "new_text": "x",
            }
        ),
    )
    assert miss.is_error
    assert "closest line around line 2" in miss.output


def test_edit_file_preserves_line_endings(tmp_path: Path) -> None:
    import json

    ws = tmp_path / "ws"
    ws.mkdir()
    reg = build_default_registry(ws)

    def _edit(name: str, old: str, new: str, **extra: object) -> str:
        args = {"path": name, "old_text": old, "new_text": new, **extra}
        res = reg.execute("edit_file", json.dumps(args))
        assert not res.is_error, res.output
        return res.output

    # Multi-line new_text in a CRLF file gets CRLF, even on a direct match.
    crlf = ws / "crlf.txt"
    crlf.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    _edit("crlf.txt", "two", "two\ntwo-b")
    assert crlf.read_bytes() == b"one\r\ntwo\r\ntwo-b\r\nthree\r\n"

    # LF old_text spanning CRLF lines still matches; a$1 is taken literally.
    _edit("crlf.txt", "two\ntwo-b\n", "a$1\\1\n")
    assert crlf.read_bytes() == b"one\r\na$1\\1\r\nthree\r\n"

    # Mixed endings: only the replaced region changes.
    mixed = ws / "mixed.txt"
    mixed.write_bytes(b"one\ntwo\r\nthree\r\nfour\n")
    _edit("mixed.txt", "two\nthree", "X\nY")
    assert mixed.read_bytes() == b"one\nX\r\nY\r\nfour\n"

    # replace_all on a CRLF file.
    many = ws / "many.txt"
    many.write_bytes(b"a\r\nb\r\na\r\nb\r\n")
    out = _edit("many.txt", "a\nb", "c", replace_all=True)
    assert "2 replacement(s)" in out
    assert many.read_bytes() == b"c\r\nc\r\n"

    # LF files are untouched by any of this.
    lf = ws / "lf.txt"
    lf.write_bytes(b"one\ntwo\n")
    _edit("lf.txt", "two", "two\nthree")
    assert lf.read_bytes() == b"one\ntwo\nthree\n"
