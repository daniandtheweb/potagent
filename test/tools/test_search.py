"""Tests for workspace search tools (glob and grep)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from potagent.tools.registry import build_default_registry


def test_glob_and_grep_skip_ignored_and_binaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / ".git").mkdir()
    (ws / "__pycache__").mkdir()
    (ws / "node_modules" / "pkg").mkdir(parents=True)

    (ws / "src" / "main.py").write_text(
        "def NeedleFunc():\n    return 42\n", encoding="utf-8"
    )
    (ws / "README.md").write_text("NeedleFunc docs\n", encoding="utf-8")
    (ws / ".git" / "ignored.py").write_text("NeedleFunc\n", encoding="utf-8")
    (ws / "__pycache__" / "cached.py").write_text("NeedleFunc\n", encoding="utf-8")
    (ws / "node_modules" / "pkg" / "idx.py").write_text(
        "NeedleFunc\n", encoding="utf-8"
    )
    (ws / "src" / "bin.dat").write_bytes(b"\x00NeedleFunc\x00")

    reg = build_default_registry(ws)

    g_res = reg.execute("glob", '{"pattern": "**/*.py"}')
    assert not g_res.is_error
    assert g_res.output == "src/main.py"

    def _check_grep() -> None:
        all_hits = reg.execute("grep", '{"pattern": "NeedleFunc"}')
        assert not all_hits.is_error
        assert "README.md:1:NeedleFunc docs" in all_hits.output
        assert "src/main.py:1:def NeedleFunc():" in all_hits.output
        assert ".git" not in all_hits.output
        assert "__pycache__" not in all_hits.output
        assert "node_modules" not in all_hits.output
        assert "bin.dat" not in all_hits.output

        ci_py = reg.execute(
            "grep",
            '{"pattern": "needlefunc", "case_sensitive": false, "glob": "*.py"}',
        )
        assert not ci_py.is_error
        assert ci_py.output == "src/main.py:1:def NeedleFunc():"

    # Exercise rg fast-path (if installed) and pure-Python fallback.
    _check_grep()
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    _check_grep()


def test_glob_pattern_relative_to_base_directory(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "pkg" / "src" / "deep").mkdir(parents=True)
    (ws / "pkg" / "src" / "a.py").write_text("x\n", encoding="utf-8")
    (ws / "pkg" / "src" / "deep" / "b.py").write_text("x\n", encoding="utf-8")
    reg = build_default_registry(ws)

    res = reg.execute("glob", '{"pattern": "src/*.py", "path": "pkg"}')
    assert res.output.splitlines() == ["pkg/src/a.py"]
    res = reg.execute("glob", '{"pattern": "pkg/src/**/*.py", "path": "pkg"}')
    assert res.output.splitlines() == ["pkg/src/a.py", "pkg/src/deep/b.py"]
    res = reg.execute("glob", '{"pattern": "src/*.py"}')
    assert res.output == "(no matching files)"
