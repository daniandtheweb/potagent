"""Tests for the code shared by the glob and grep tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from potagent.tools.search.shared import path_filter


def test_path_filter_includes(tmp_path: Path) -> None:
    matches = path_filter("src/*.{ts,tsx}", tmp_path, ".")
    assert matches("src/a.ts")
    assert matches("src/b.tsx")
    assert not matches("src/c.py")
    assert not matches("lib/a.ts")


def test_path_filter_excludes(tmp_path: Path) -> None:
    matches = path_filter("!*.md", tmp_path, ".")
    assert matches("src/a.py")
    assert not matches("README.md")
    assert not matches("docs/guide.md")
    # The "!" comes before the "./" it strips
    matches = path_filter("!./src/**", tmp_path, ".")
    assert matches("README.md")
    assert not matches("src/deep/a.py")


def test_path_filter_smart_case(tmp_path: Path) -> None:
    assert path_filter("*.md", tmp_path, ".")("README.MD")
    assert not path_filter("*.MD", tmp_path, ".")("readme.md")
    assert path_filter("!*.md", tmp_path, ".")("README.MD") is False


def test_path_filter_absolute_inside_folder(tmp_path: Path) -> None:
    folder = tmp_path.resolve()
    assert path_filter(f"{folder}/src/*.py", folder, ".")("src/a.py")
    assert not path_filter(f"!{folder}/src/*.py", folder, ".")("src/a.py")
    with pytest.raises(ValueError, match="is outside"):
        path_filter("/elsewhere/*.py", folder, ".")


def test_path_filter_bad_globs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="glob must not be empty"):
        path_filter("!", tmp_path, ".", label="glob")
    with pytest.raises(ValueError, match="pattern must not be empty"):
        path_filter("  ", tmp_path, ".")
    with pytest.raises(ValueError, match="without a matching"):
        path_filter("src/{a", tmp_path, ".")
