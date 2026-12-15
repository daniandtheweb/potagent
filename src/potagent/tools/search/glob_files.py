"""Workspace file-globbing tool."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from pathlib import Path, PurePosixPath
from typing import Any

from potagent.tools.common import (
    DEFAULT_IGNORE_DIRS,
    expand_braces,
    matches_glob,
    positive_int_arg,
)
from potagent.tools.paths import display_path, missing_path_message, resolve_path
from potagent.tools.search.ripgrep import find_rg, stream_rg
from potagent.tools.spec import ToolExecutionResult, ToolSpec

DEFAULT_LIMIT = 1_000
MAX_BYTES = 50 * 1024


def _rg_files(
    rg: str, folder: Path, is_cancelled: Callable[[], bool] | None
) -> Generator[str, None, None]:
    """Every file under folder that .gitignore doesn't exclude, relative to it.

    rg only lists the files; the pattern is matched afterwards. A pattern
    passed to rg with --glob would override .gitignore for whatever it
    matches: "**" would list all of an ignored node_modules.
    """
    args = [
        "--files",
        "--hidden",
        # Follow .gitignore outside git repositories too
        "--no-require-git",
        "--null",
        # Hidden files are wanted, but never the repository's own data
        "--glob=!.git",
        ".",
    ]
    for path in stream_rg(rg, args, folder, separator=b"\0", is_cancelled=is_cancelled):
        yield path.removeprefix("./")


def _walk_files(
    folder: Path, is_cancelled: Callable[[], bool] | None
) -> Generator[str, None, None]:
    """Every file under folder, relative to it, found without rg.

    It can't follow .gitignore, so it skips the usual generated folders.
    """
    for dirpath, dirnames, filenames in os.walk(folder):
        if is_cancelled is not None and is_cancelled():
            return
        dirnames[:] = [name for name in dirnames if name not in DEFAULT_IGNORE_DIRS]
        base = PurePosixPath(Path(dirpath).relative_to(folder).as_posix())
        for name in filenames:
            yield (base / name).as_posix()


def _clean_pattern(pattern: str, folder: Path, shown: str) -> str:
    """The pattern relative to the searched folder, without a leading "./"."""
    if pattern.startswith("/"):
        # An absolute pattern inside the folder is turned into a relative one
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


def _run_glob(
    root: Path,
    args: dict[str, Any],
    *,
    is_cancelled: Callable[[], bool] | None = None,
) -> str | ToolExecutionResult:
    raw_path = str(args.get("path") or ".")
    limit = positive_int_arg(args, "limit") or DEFAULT_LIMIT

    folder = resolve_path(root, raw_path)
    shown = display_path(root, folder)
    if not folder.exists():
        raise FileNotFoundError(missing_path_message(root, raw_path))
    if not folder.is_dir():
        raise NotADirectoryError(f"{shown} is not a directory.")

    pattern = _clean_pattern(str(args["pattern"]).strip(), folder, shown)
    if not pattern:
        raise ValueError("pattern must not be empty")
    # Reports a bad pattern, such as an unclosed "{", before searching
    expand_braces(pattern)
    # Smart case, as in pi: a capital letter makes the pattern case-sensitive
    ignore_case = pattern == pattern.lower()

    # Both ways of listing files share one matcher, so a pattern means the
    # same with or without rg
    rg = find_rg()
    if rg is not None:
        files = _rg_files(rg, folder, is_cancelled)
    else:
        files = _walk_files(folder, is_cancelled)

    lines: list[str] = []
    used_bytes = 0
    more = False
    try:
        for path in files:
            if not matches_glob(path, pattern, ignore_case=ignore_case):
                continue
            line = display_path(root, folder / path)
            used_bytes += len(line.encode("utf-8")) + 1
            if len(lines) == limit or used_bytes > MAX_BYTES:
                more = True
                break
            lines.append(line)
    finally:
        # Stops rg as soon as there are enough results
        files.close()

    if is_cancelled is not None and is_cancelled():
        return ToolExecutionResult("[cancelled by user]", is_error=True)
    if not lines:
        return f"No files found matching {pattern!r} in {shown}"
    if more:
        if len(lines) == limit:
            reason = f"{limit} results limit reached. Use limit={limit * 2} or"
        else:
            reason = f"{MAX_BYTES // 1024} KB limit reached. Use"
        lines.append(f"[{reason} a narrower pattern or path to see more.]")
    return "\n".join(lines)


def make_glob_tool(root: Path) -> ToolSpec:
    """Create the glob tool specification."""
    return ToolSpec(
        name="glob",
        description=(
            "Find files by glob pattern, such as '**/*.py', '*.{ts,tsx}' or "
            "'src/**/test_*.py'. A pattern without '/' matches file names at any "
            "depth; a pattern with '/' is relative to path. An all-lowercase "
            "pattern ignores case. Skips files ignored by .gitignore and includes "
            "hidden files. Lists files only; use list_dir to see a folder. "
            f"Returns up to {DEFAULT_LIMIT} paths by default."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern to match file paths against.",
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Folder to search, relative to the workspace or absolute "
                        "(default: the workspace)."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        f"Maximum number of paths to return (default {DEFAULT_LIMIT})."
                    ),
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        handler=lambda args, **kw: _run_glob(root, args, **kw),
        supports_cancel=True,
    )
