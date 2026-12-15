"""Tests for the grep tool, run against both ripgrep and the Python fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from potagent.tools.registry import build_default_registry
from potagent.tools.search import grep
from potagent.tools.search.ripgrep import find_rg
from potagent.tools.spec import ToolExecutionResult

FILES = {
    "README.md": "# Project\nThe needle is here.\n",
    "src/app.py": "import os\n\n\ndef Needle():\n    return 1\n",
    "src/util.ts": "export const needle = 1;\n",
    "notes:2024.txt": "needle in a colon file\n",
    ".github/ci.yml": "run: needle\n",
    ".git/config": "needle\n",
    "node_modules/pkg/index.js": "needle\n",
}


@pytest.fixture(params=["rg", "python"])
def engine(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "rg" and find_rg() is None:
        pytest.skip("ripgrep is not installed")
    if request.param == "python":
        monkeypatch.setattr(grep, "find_rg", lambda: None)
    return request.param


@pytest.fixture
def ws(tmp_path: Path, engine: str) -> Path:
    workspace = tmp_path / "ws"
    for name, text in FILES.items():
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (workspace / ".gitignore").write_text("node_modules/\n*.log\n")
    return workspace


def run(ws: Path, pattern: str, **args: object) -> ToolExecutionResult:
    registry = build_default_registry(ws, enable_web=False)
    return registry.execute("grep", json.dumps({"pattern": pattern, **args}))


def found(ws: Path, pattern: str, **args: object) -> list[str]:
    result = run(ws, pattern, **args)
    assert not result.is_error, result.output
    if result.output.startswith("No matches found"):
        return []
    return sorted(result.output.splitlines())


def test_output_format_and_skipped_files(ws: Path) -> None:
    assert found(ws, "needle") == [
        ".github/ci.yml:1: run: needle",
        "README.md:2: The needle is here.",
        "notes:2024.txt:1: needle in a colon file",
        "src/app.py:4: def Needle():",
        "src/util.ts:1: export const needle = 1;",
    ]


def test_smart_case_and_ignore_case(ws: Path) -> None:
    assert found(ws, "Needle") == ["src/app.py:4: def Needle():"]
    assert len(found(ws, "Needle", ignore_case=True)) == 5
    # An escape such as \W is not a capital letter
    assert found(ws, r"\Wneedle\(") == ["src/app.py:4: def Needle():"]


def test_literal(ws: Path) -> None:
    (ws / "calc.txt").write_text("a+b\naab\n")
    assert found(ws, "a+b", path="calc.txt") == ["calc.txt:2: aab"]
    assert found(ws, "a+b", path="calc.txt", literal=True) == ["calc.txt:1: a+b"]


def test_glob_filter(ws: Path) -> None:
    assert found(ws, "needle", glob="*.{ts,md}") == [
        "README.md:2: The needle is here.",
        "src/util.ts:1: export const needle = 1;",
    ]
    assert found(ws, "needle", glob="src/*.ts") == [
        "src/util.ts:1: export const needle = 1;"
    ]
    assert len(found(ws, "needle", glob="!src/**")) == 3
    # A glob naming ignored files doesn't bring them back
    assert found(ws, "needle", glob="*.js") == []


def test_context(ws: Path) -> None:
    lines = "\n".join(["x"] * 3 + ["hit 4", "x", "hit 6"] + ["x"] * 4 + ["hit 11"])
    (ws / "ctx.txt").write_text(lines + "\n")
    result = run(ws, "hit", path="ctx.txt", context=1)
    assert result.output.splitlines() == [
        "ctx.txt-3- x",
        "ctx.txt:4: hit 4",
        "ctx.txt-5- x",
        "ctx.txt:6: hit 6",
        "ctx.txt-7- x",
        "ctx.txt-10- x",
        "ctx.txt:11: hit 11",
    ]


def test_limit_counts_matches_only(ws: Path) -> None:
    (ws / "many.txt").write_text("".join(f"x\nhit {i}\n" for i in range(5)))
    result = run(ws, "hit", path="many.txt", limit=2, context=1)
    assert result.output.splitlines() == [
        "many.txt-1- x",
        "many.txt:2: hit 0",
        "many.txt-3- x",
        "many.txt:4: hit 1",
        # After-context of the last match shown, though it's also before the next
        "many.txt-5- x",
        "[2 matches limit reached. Use limit=4 or a narrower pattern or path "
        "to see more.]",
    ]
    # Exactly as many matches as the limit: no notice
    assert len(run(ws, "hit", path="many.txt", limit=5).output.splitlines()) == 5


def test_byte_limit(ws: Path) -> None:
    (ws / "big.txt").write_text(("hit " + "x" * 400 + "\n") * 200)
    lines = run(ws, "hit", path="big.txt", limit=1000).output.splitlines()
    assert lines[-1] == (
        "[50 KB limit reached. Use a narrower pattern or path to see more.]"
    )
    assert 100 < len(lines) < 200


def test_long_lines_are_cut(ws: Path) -> None:
    (ws / "min.js").write_text("hit" + "x" * 1000 + "\n")
    lines = run(ws, "hit", path="min.js").output.splitlines()
    assert lines[0] == "min.js:1: hit" + "x" * 497 + " [...]"
    assert lines[1] == (
        "[Some lines were cut at 500 characters. Use read_file to see them in full.]"
    )


def test_carriage_returns(ws: Path) -> None:
    (ws / "crlf.txt").write_bytes(b"one\r\nhit two\r\n")
    (ws / "cr.txt").write_bytes(b"a\rhit\rb\n")
    assert found(ws, "hit", glob="*.txt") == [
        "cr.txt:1: a\\rhit\\rb",
        "crlf.txt:2: hit two",
    ]


def test_lines_split_on_newline_only(ws: Path) -> None:
    # The same file as in test_read_file.py: line numbers must agree with it
    (ws / "a.txt").write_bytes(b"one\x0ctwo\nthree\rfour\nMARK\n")
    assert found(ws, "MARK") == ["a.txt:3: MARK"]
    assert found(ws, "four") == ["a.txt:2: three\\rfour"]


def test_binary_files_are_skipped(ws: Path) -> None:
    (ws / "data.bin").write_bytes(b"needle\0needle\n")
    assert not any(line.startswith("data.bin") for line in found(ws, "needle"))
    result = run(ws, "needle", path="data.bin")
    assert result.output == "data.bin is a binary file; grep skips binary files."


def test_paths(ws: Path, tmp_path: Path) -> None:
    assert found(ws, "needle", path="src") == [
        "src/app.py:4: def Needle():",
        "src/util.ts:1: export const needle = 1;",
    ]
    assert found(ws, "Needle", path="src/app.py") == ["src/app.py:4: def Needle():"]

    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x.md").write_text("needle\n")
    outside = (tmp_path / "other" / "x.md").resolve().as_posix()
    assert found(ws, "needle", path="../other") == [f"{outside}:1: needle"]

    missing = run(ws, "needle", path="scr")
    assert missing.is_error
    assert "src" in missing.output


def test_errors(ws: Path) -> None:
    assert run(ws, "").output == "Error: pattern must not be empty"
    bad_regex = run(ws, "needle(")
    assert bad_regex.is_error
    assert "needle(" in bad_regex.output
    assert run(ws, "x", glob="!").output == "Error: glob must not be empty"
    assert run(ws, "x", context=-1).is_error
    assert run(ws, "x", limit=0).is_error


def test_no_matches(ws: Path) -> None:
    assert run(ws, "zebra").output == "No matches found for 'zebra' in ."


def test_cancel(ws: Path) -> None:
    registry = build_default_registry(ws, enable_web=False)
    result = registry.execute(
        "grep", json.dumps({"pattern": "needle"}), is_cancelled=lambda: True
    )
    assert result.is_error
    assert result.output == "[cancelled by user]"
