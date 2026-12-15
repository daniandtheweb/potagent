"""Tests for the glob tool, run against both ripgrep and the Python fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from potagent.tools.registry import build_default_registry
from potagent.tools.search import glob_files
from potagent.tools.search.ripgrep import find_rg
from potagent.tools.spec import ToolExecutionResult

FILES = [
    "README.md",
    "notes.txt",
    "src/app.ts",
    "src/view.tsx",
    "src/Util.TS",
    "src/deep/a/b/c.py",
    ".github/workflows/ci.yml",
    ".env",
    ".git/config",
    "node_modules/pkg/index.js",
]


@pytest.fixture(params=["rg", "walk"])
def engine(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "rg" and find_rg() is None:
        pytest.skip("ripgrep is not installed")
    if request.param == "walk":
        monkeypatch.setattr(glob_files, "find_rg", lambda: None)
    return request.param


@pytest.fixture
def ws(tmp_path: Path, engine: str) -> Path:
    workspace = tmp_path / "ws"
    for name in FILES:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    # rg follows .gitignore; the fallback skips node_modules by name
    (workspace / ".gitignore").write_text("node_modules/\n")
    return workspace


def glob(ws: Path, pattern: str, **args: object) -> ToolExecutionResult:
    registry = build_default_registry(ws, enable_web=False)
    return registry.execute("glob", json.dumps({"pattern": pattern, **args}))


def paths(ws: Path, pattern: str, **args: object) -> list[str]:
    result = glob(ws, pattern, **args)
    assert not result.is_error, result.output
    if result.output.startswith("No files found"):
        return []
    return sorted(result.output.splitlines())


def test_name_patterns_match_at_any_depth(ws: Path) -> None:
    assert paths(ws, "*.py") == ["src/deep/a/b/c.py"]
    assert paths(ws, "**/*.py") == ["src/deep/a/b/c.py"]


def test_smart_case(ws: Path) -> None:
    # The case from a real session: "*eadme*" must find README.md
    assert paths(ws, "*eadme*") == ["README.md"]
    assert paths(ws, "*.ts") == ["src/Util.TS", "src/app.ts"]
    # A capital letter makes the pattern case-sensitive
    assert paths(ws, "*.TS") == ["src/Util.TS"]


def test_braces(ws: Path) -> None:
    assert paths(ws, "src/*.{ts,tsx}") == [
        "src/Util.TS",
        "src/app.ts",
        "src/view.tsx",
    ]


def test_patterns_with_a_slash_are_relative_to_path(ws: Path) -> None:
    assert paths(ws, "src/*.tsx") == ["src/view.tsx"]
    assert paths(ws, "./src/*.tsx") == ["src/view.tsx"]
    assert paths(ws, "*.tsx", path="src") == ["src/view.tsx"]
    assert paths(ws, "a/**/*.py", path="src/deep") == ["src/deep/a/b/c.py"]
    # Relative to path only: "src/" is not below src
    assert "No files found" in glob(ws, "src/*.tsx", path="src").output
    # An absolute pattern inside path works too
    assert paths(ws, f"{ws.resolve()}/src/*.tsx") == ["src/view.tsx"]


def test_hidden_files_are_included_but_not_git(ws: Path) -> None:
    assert paths(ws, "*.yml") == [".github/workflows/ci.yml"]
    assert paths(ws, ".env") == [".env"]
    everything = paths(ws, "**")
    assert ".gitignore" in everything
    assert not any(path.startswith(".git/") for path in everything)


def test_ignored_folders_are_skipped(ws: Path) -> None:
    assert paths(ws, "*.js") == []


def test_exclusion(ws: Path) -> None:
    assert paths(ws, "!**/*.{ts,tsx,md,txt,yml}") == [
        ".env",
        ".gitignore",
        "src/deep/a/b/c.py",
    ]


def test_only_files_match(ws: Path) -> None:
    assert "No files found matching 'src' in ." in glob(ws, "src").output


def test_limit(ws: Path) -> None:
    result = glob(ws, "src/*", limit=2)
    lines = result.output.splitlines()
    assert len(lines) == 3
    assert lines[-1] == (
        "[2 results limit reached. Use limit=4 or a narrower pattern or path "
        "to see more.]"
    )
    # Exactly as many files as the limit: no notice
    assert len(glob(ws, "src/*", limit=3).output.splitlines()) == 3


def test_byte_limit(ws: Path) -> None:
    folder = ws / "long"
    folder.mkdir()
    for i in range(600):
        (folder / f"{i:03d}_{'x' * 100}.txt").write_text("x")
    lines = glob(ws, "long/*").output.splitlines()
    assert (
        lines[-1]
        == "[50 KB limit reached. Use a narrower pattern or path to see more.]"
    )
    assert 400 < len(lines) < 600


def test_paths_outside_the_workspace_are_absolute(ws: Path, tmp_path: Path) -> None:
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x.md").write_text("x")
    expected = (tmp_path / "other" / "x.md").resolve().as_posix()
    assert paths(ws, "*.md", path="../other") == [expected]


def test_bad_paths_and_patterns(ws: Path) -> None:
    missing = glob(ws, "*.py", path="scr")
    assert missing.is_error
    assert "Did you mean: src?" in missing.output or "src/" in missing.output

    not_folder = glob(ws, "*", path="README.md")
    assert not_folder.output == "Error: README.md is not a directory."

    unclosed = glob(ws, "src/{a")
    assert unclosed.is_error
    assert "{" in unclosed.output

    assert glob(ws, " ").output == "Error: pattern must not be empty"
    outside = glob(ws, "/etc/*.conf")
    assert outside.is_error
    assert "is outside ." in outside.output


def test_cancel(ws: Path) -> None:
    registry = build_default_registry(ws, enable_web=False)
    result = registry.execute(
        "glob", json.dumps({"pattern": "**"}), is_cancelled=lambda: True
    )
    assert result.is_error
    assert result.output == "[cancelled by user]"


def test_gitignore_is_followed_with_rg(ws: Path, engine: str) -> None:
    if engine != "rg":
        pytest.skip("only ripgrep follows .gitignore")
    (ws / "target").mkdir()
    (ws / "target" / "out.rs").write_text("x")
    (ws / ".gitignore").write_text("node_modules/\ntarget/\n*.txt\n")
    # No .git here: --no-require-git makes rg follow .gitignore anyway
    (ws / ".git" / "config").unlink()
    (ws / ".git").rmdir()
    assert paths(ws, "*.rs") == []
    # A pattern naming ignored files doesn't bring them back
    assert paths(ws, "*.txt") == []
    assert not any(path.startswith("node_modules/") for path in paths(ws, "**"))
