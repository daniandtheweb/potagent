"""Tests for shared workspace sandbox, truncation, binary, and glob helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from potagent.tools.common import (
    clip_line,
    expand_braces,
    is_binary_bytes,
    matches_glob,
    resolve_in_workspace,
    truncate_head,
    truncate_tail,
)


def test_resolve_in_workspace(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    inside = resolve_in_workspace(root, "sub/file.txt")
    assert inside == root / "sub" / "file.txt"

    with pytest.raises(ValueError, match="escapes workspace"):
        resolve_in_workspace(root, "../outside.txt")


def test_clip_and_truncate_head_and_tail() -> None:
    assert clip_line("abc", limit=5) == "abc"
    clipped = clip_line("abcdef", limit=3)
    assert clipped == "abc ... [truncated 3 chars]"

    assert truncate_head([], max_lines=5, max_bytes=100) == ([], False, 0)
    kept, trunc, omitted = truncate_head(["a", "b", "c"], max_lines=2, max_bytes=100)
    assert (kept, trunc, omitted) == (["a", "b"], True, 1)

    kept_b, trunc_b, omitted_b = truncate_head(
        ["aaaa", "bbbb", "cccc"], max_lines=10, max_bytes=6
    )
    assert (kept_b, trunc_b, omitted_b) == (["aaaa"], True, 2)

    assert truncate_tail("", max_lines=5, max_bytes=100) == ("", False, 0)
    assert truncate_tail("\n\n", max_lines=5, max_bytes=100) == ("", False, 0)
    tail, t_trunc, t_omitted = truncate_tail(
        "one\ntwo\nthree\n", max_lines=2, max_bytes=100
    )
    assert (tail, t_trunc, t_omitted) == ("two\nthree", True, 1)

    tail_b, tb_trunc, tb_omitted = truncate_tail(
        "aaaa\nbbbb\ncccc", max_lines=10, max_bytes=6
    )
    assert (tail_b, tb_trunc, tb_omitted) == ("cccc", True, 2)


def test_is_binary_bytes_and_matches_glob() -> None:
    assert is_binary_bytes(b"") is False
    assert is_binary_bytes(b"hello\x00world") is True
    # Valid UTF-8 sliced mid-character near end should still count as text.
    sample = ("héllo " + "😀").encode("utf-8")[:-1]
    assert is_binary_bytes(sample) is False
    assert is_binary_bytes(b"\x01\x02\x03\x04abc") is True
    assert is_binary_bytes(bytes(range(128, 200))) is True

    assert matches_glob("src/app.py", "") is True
    assert matches_glob("src/app.py", "**/*.py") is True
    assert matches_glob("app.py", "**/*.py") is True
    assert matches_glob("src/app.py", "*.txt") is False


def test_matches_glob_keeps_leading_dot_of_dotfile_patterns() -> None:
    assert matches_glob(".github/ci.yml", ".github/*.yml") is True
    assert matches_glob(".env", ".env") is True
    assert matches_glob(".env.local", ".env*") is True
    assert matches_glob("environment.py", ".env*") is False
    assert matches_glob("github/ci.yml", ".github/*.yml") is False

    # A real "./" or "/" prefix is still dropped.
    assert matches_glob("src/app.py", "./src/*.py") is True
    assert matches_glob("src/app.py", "././src/*.py") is True
    assert matches_glob("src/app.py", "/src/*.py") is True
    assert matches_glob(".env", "./.env") is True
    assert matches_glob("src/app.py", "./") is True


def test_matches_glob_star_and_double_star_semantics() -> None:
    # "**" spans zero or more directories.
    assert matches_glob("src/a.py", "src/**/*.py") is True
    assert matches_glob("src/x/a.py", "src/**/*.py") is True
    assert matches_glob("src/x/y/a.py", "src/**/*.py") is True
    assert matches_glob("lib/src/a.py", "src/**/*.py") is False
    assert matches_glob("src/x/a.py", "src/**") is True
    assert matches_glob("src/x/a.py", "src/") is True
    assert matches_glob("a/b/test_x.py", "**/test_*.py") is True

    # "*" and "?" never cross a directory separator.
    assert matches_glob("src/a.ts", "src/*.ts") is True
    assert matches_glob("src/a/b.ts", "src/*.ts") is False
    assert matches_glob("src/ab.ts", "src/?.ts") is False
    assert matches_glob("a/b/c.py", "*/c.py") is False

    # A pattern without "/" matches the file name at any depth.
    assert matches_glob("a/b/c.py", "*.py") is True
    assert matches_glob("a/b/Makefile", "Makefile") is True
    assert matches_glob("a/Makefile.bak", "Makefile") is False

    # Character classes and literal regex metacharacters.
    assert matches_glob("src/a1.py", "src/a[0-9].py") is True
    assert matches_glob("src/ab.py", "src/a[!0-9].py") is True
    assert matches_glob("src/a1.py", "src/a[!0-9].py") is False
    assert matches_glob("src/a+b(1).py", "src/a+b(1).py") is True
    assert matches_glob("src/a[.py", "src/a[.py") is True


def test_matches_glob_braces() -> None:
    assert matches_glob("src/app.ts", "*.{ts,tsx}") is True
    assert matches_glob("src/view.tsx", "*.{ts,tsx}") is True
    assert matches_glob("src/app.js", "*.{ts,tsx}") is False
    # A group can hold a "/", and groups can nest
    assert matches_glob("test/a.py", "{src,test}/*.py") is True
    assert matches_glob("lib/a.py", "{src,test}/*.py") is False
    assert matches_glob("a.d.ts", "*.{js,{d.,}ts}") is True
    # An empty option stands for nothing, as in shell brace expansion
    assert matches_glob("main.py", "main{,.bak}.py") is True
    assert matches_glob("main.bak.py", "main{,.bak}.py") is True
    # A "}" alone is an ordinary character; a "{" alone is an error, as in rg
    assert matches_glob("a}b.txt", "a}b.txt") is True
    with pytest.raises(ValueError, match="without a matching"):
        matches_glob("a{b.txt", "a{b.txt")


def test_expand_braces() -> None:
    assert expand_braces("*.py") == ("*.py",)
    assert expand_braces("*.{ts,tsx}") == ("*.ts", "*.tsx")
    assert expand_braces("{a,b}{1,2}") == ("a1", "a2", "b1", "b2")
    assert expand_braces("{a,{b,c}}") == ("a", "b", "c")
    with pytest.raises(ValueError, match="too many"):
        expand_braces("{a,b}" * 11)


def test_matches_glob_ignore_case() -> None:
    assert matches_glob("README.md", "*eadme*") is False
    assert matches_glob("README.md", "*eadme*", ignore_case=True) is True
    assert matches_glob("src/Util.TS", "src/*.{ts,tsx}", ignore_case=True) is True
    assert matches_glob("SRC/a.py", "src/*.py", ignore_case=True) is True
