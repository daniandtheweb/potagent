"""Tests for resolving tool paths and explaining missing ones."""

from __future__ import annotations

from pathlib import Path

import pytest

from potagent.tools.paths import (
    display_path,
    missing_path_message,
    resolve_path,
    similar_names,
)


def test_resolve_path_relative_absolute_and_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path.resolve()
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))

    assert resolve_path(root, "src/a.py") == root / "src" / "a.py"
    assert resolve_path(root, "../out.txt") == root.parent / "out.txt"
    assert resolve_path(root, "/etc/hosts") == Path("/etc/hosts").resolve()
    assert resolve_path(root, "~/notes.md") == (home / "notes.md").resolve()


def test_display_path(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    assert display_path(root, root / "src" / "a.py") == "src/a.py"
    assert display_path(root, root) == "."
    assert display_path(root, Path("/etc/hosts")) == "/etc/hosts"


def test_similar_names_order() -> None:
    names = ["readme.md", "README.txt", "main.py", "mian.rs", "docs/"]
    assert similar_names(names, "README.md") == ["readme.md", "README.txt"]
    assert similar_names(names, "main.rs") == ["main.py", "mian.rs"]
    assert similar_names(names, "doc") == ["docs/"]
    assert similar_names(names, "zzz") == []
    # The name itself is never suggested.
    assert similar_names(["a.py"], "a.py") == []


def test_missing_file_suggests_names_from_its_folder(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    (root / "src").mkdir()
    (root / "src" / "config.py").write_text("", encoding="utf-8")

    message = missing_path_message(root, "src/confg.py")
    assert message.startswith("File not found: src/confg.py")
    assert "Did you mean: src/config.py?" in message

    (root / "Makefile").write_text("", encoding="utf-8")
    assert "Did you mean: Makefile?" in missing_path_message(root, "makefile")


def test_missing_folder_names_the_nearest_existing_one(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    (root / "src" / "tools").mkdir(parents=True)

    message = missing_path_message(root, "src/tool/read.py")
    assert "The folder src/tool does not exist." in message
    assert "The nearest folder that does is src." in message
    assert "Did you mean: src/tools/?" in message


def test_file_used_as_a_folder(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    (root / "a.txt").write_text("", encoding="utf-8")
    assert "a.txt is a file, not a folder." in missing_path_message(root, "a.txt/b")


def test_no_suggestions_when_nothing_is_close(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    (root / "alpha.py").write_text("", encoding="utf-8")
    assert missing_path_message(root, "zzz.md") == "File not found: zzz.md"
