"""Tests for workspace filesystem tools (list_dir, write_file)."""

from __future__ import annotations

from pathlib import Path

from potagent.tools.registry import build_default_registry


def test_list_write_and_workspace_sandbox(tmp_path: Path) -> None:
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

    # Workspace escape blocked
    esc = reg.execute("write_file", '{"path": "../secret.txt", "content": "x"}')
    assert esc.is_error
    assert "escapes workspace" in esc.output
