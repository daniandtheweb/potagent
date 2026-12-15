"""Tests for the list_dir tool."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from potagent.tools.registry import build_default_registry
from potagent.tools.spec import ToolExecutionResult


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return workspace


def ls(ws: Path, **args: object) -> ToolExecutionResult:
    registry = build_default_registry(ws, enable_web=False)
    return registry.execute("list_dir", json.dumps(args))


def test_order_hidden_files_and_symlinks(ws: Path) -> None:
    for name in ["src", "Docs", ".github"]:
        (ws / name).mkdir()
    for name in ["README.md", "b.txt", ".env"]:
        (ws / name).write_text("x")
    os.symlink("src", ws / "link_to_src")
    os.symlink("nowhere", ws / "broken")
    assert ls(ws).output.splitlines() == [
        ".github/",
        "Docs/",
        "link_to_src/ -> src",
        "src/",
        ".env",
        "b.txt",
        "broken -> nowhere",
        "README.md",
    ]


def test_limit(ws: Path) -> None:
    for i in range(5):
        (ws / f"f{i}.txt").write_text("x")
    assert ls(ws, limit=2).output.splitlines() == [
        "f0.txt",
        "f1.txt",
        "[2 entries limit reached. Use limit=4, or glob to find specific files.]",
    ]
    # Exactly as many entries as the limit: no notice
    assert len(ls(ws, limit=5).output.splitlines()) == 5
    assert ls(ws, limit="lots").output == (
        "Error: limit must be a positive integer, got 'lots'"
    )


def test_byte_limit(ws: Path) -> None:
    for i in range(400):
        (ws / f"{i:03d}_{'x' * 200}.txt").write_text("x")
    lines = ls(ws).output.splitlines()
    assert lines[-1] == "[50 KB limit reached. Use glob to find specific files.]"
    assert 200 < len(lines) < 400


def test_paths(ws: Path, tmp_path: Path) -> None:
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("x")
    (ws / "README.md").write_text("x")
    assert ls(ws, path="src").output == "app.py"
    assert ls(ws, path="README.md").output == (
        "Error: README.md is a file; use read_file to read it."
    )
    missing = ls(ws, path="scr")
    assert missing.is_error
    assert "src" in missing.output
    # Outside the workspace is allowed
    assert ls(ws, path="..").output == "ws/"


def test_empty_and_unreadable(ws: Path) -> None:
    (ws / "empty").mkdir()
    assert ls(ws, path="empty").output == "empty is empty."
    locked = ws / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("running as a user who can read any folder")
        assert ls(ws, path="locked").output == (
            "Error: Cannot list locked: permission denied."
        )
    finally:
        locked.chmod(0o755)
