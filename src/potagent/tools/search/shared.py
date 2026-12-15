"""What the glob and grep tools share: where to search and how much to show."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator, Iterable
from pathlib import Path, PurePosixPath
from typing import Literal

from potagent.tools.common import DEFAULT_IGNORE_DIRS, expand_braces, matches_glob
from potagent.tools.paths import display_path, missing_path_message, resolve_path
from potagent.tools.spec import ToolExecutionResult

MAX_BYTES = 50 * 1024

# What rg skips: hidden files are wanted, .gitignore is followed outside git
# repositories too, and the repository's own data never is
RG_SCOPE_ARGS = ("--hidden", "--no-require-git", "--glob=!.git")

CANCELLED = ToolExecutionResult("[cancelled by user]", is_error=True)

Cut = Literal["limit", "bytes"]


def resolve_search_path(
    root: Path, raw_path: str, *, files_allowed: bool
) -> tuple[Path, str]:
    """The path to search and how it is shown, or an error saying what is wrong.

    A missing path gets "Did you mean" suggestions. A file is only accepted
    when files_allowed; otherwise the path must be a folder.
    """
    target = resolve_path(root, raw_path)
    shown = display_path(root, target)
    if not target.exists():
        raise FileNotFoundError(missing_path_message(root, raw_path))
    if not files_allowed and not target.is_dir():
        raise NotADirectoryError(f"{shown} is not a directory.")
    return target, shown


def walk_files(
    folder: Path, is_cancelled: Callable[[], bool] | None
) -> Generator[str, None, None]:
    """Every file under folder, relative to it, for when rg isn't installed.

    It can't follow .gitignore, so it skips the usual generated folders.
    """
    for dirpath, dirnames, filenames in os.walk(folder):
        if is_cancelled is not None and is_cancelled():
            return
        dirnames[:] = [name for name in dirnames if name not in DEFAULT_IGNORE_DIRS]
        base = PurePosixPath(Path(dirpath).relative_to(folder).as_posix())
        for name in filenames:
            yield (base / name).as_posix()


def clean_glob(pattern: str, folder: Path, shown: str) -> str:
    """The glob relative to the searched folder, without a leading "./".

    An absolute glob inside the folder is turned into a relative one.
    """
    pattern = pattern.strip()
    if pattern.startswith("/"):
        try:
            pattern = PurePosixPath(pattern).relative_to(folder).as_posix()
        except ValueError:
            raise ValueError(
                f"Pattern {pattern!r} is outside {shown}; pass the folder as path "
                "and a pattern relative to it."
            ) from None
    while pattern.startswith("./"):
        pattern = pattern[2:]
    return pattern


def smart_case(pattern: str) -> bool:
    """Whether to ignore case: yes for an all-lowercase pattern, as in pi and rg."""
    return pattern == pattern.lower()


def path_filter(
    pattern: str, folder: Path, shown: str, *, label: str = "pattern"
) -> Callable[[str], bool]:
    """A test for paths relative to folder: True when they match the glob.

    A leading "!" turns it around: True for the paths that don't match.
    Case follows smart_case. A bad glob, such as an unclosed "{", is
    reported here, before any searching. label names the argument in errors.
    """
    exclude = pattern.lstrip().startswith("!")
    pattern = clean_glob(pattern.lstrip().removeprefix("!"), folder, shown)
    if not pattern:
        raise ValueError(f"{label} must not be empty")
    expand_braces(pattern)
    ignore_case = smart_case(pattern)

    def matches(path: str) -> bool:
        return matches_glob(path, pattern, ignore_case=ignore_case) != exclude

    return matches


def collect(
    entries: Iterable[tuple[str, bool]], limit: int
) -> tuple[list[str], Cut | None]:
    """Output lines up to limit counted entries or MAX_BYTES, and what cut them off.

    Each entry is a line and whether it counts toward the limit: a grep
    match counts, its context lines don't. Reaching the limit is only a cut
    when another counted entry follows, so exactly limit results get no
    notice. The caller stops the search once this returns.
    """
    lines: list[str] = []
    used_bytes = 0
    counted = 0
    for line, counts in entries:
        if counts and counted == limit:
            return lines, "limit"
        used_bytes += len(line.encode("utf-8")) + 1
        if used_bytes > MAX_BYTES:
            return lines, "bytes"
        lines.append(line)
        counted += counts
    return lines, None


def cut_notice(cut: Cut, limit: int, noun: str) -> str:
    """The notice ending output that was cut off, saying how to see more."""
    if cut == "limit":
        how = f"{limit} {noun} limit reached. Use limit={limit * 2} or"
    else:
        how = f"{MAX_BYTES // 1024} KB limit reached. Use"
    return f"[{how} a narrower pattern or path to see more.]"
