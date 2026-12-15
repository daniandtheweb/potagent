"""Tests for the list_dir workspace tool."""

from __future__ import annotations

from pathlib import Path

from potagent.tools.registry import build_default_registry


def test_list_dir_and_workspace_sandbox(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    (ws / "sub" / "hello.txt").write_text("alpha\n", encoding="utf-8")

    reg = build_default_registry(ws)

    ls_res = reg.execute("list_dir", '{"path": "."}')
    assert not ls_res.is_error
    assert "sub/" in ls_res.output

    # Workspace escape blocked
    esc = reg.execute("list_dir", '{"path": ".."}')
    assert esc.is_error
    assert "escapes workspace" in esc.output
