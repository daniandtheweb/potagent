"""Workspace file-globbing tool."""

from __future__ import annotations

from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

from potagent.tools.common import positive_int_arg
from potagent.tools.paths import display_path
from potagent.tools.search.ripgrep import find_rg, stream_rg
from potagent.tools.search.shared import (
    CANCELLED,
    RG_SCOPE_ARGS,
    collect,
    cut_notice,
    path_filter,
    resolve_search_path,
    walk_files,
)
from potagent.tools.spec import ToolExecutionResult, ToolSpec

DEFAULT_LIMIT = 1_000


def _rg_files(
    rg: str, folder: Path, is_cancelled: Callable[[], bool] | None
) -> Generator[str, None, None]:
    """Every file under folder that .gitignore doesn't exclude, relative to it.

    rg only lists the files; the pattern is matched afterwards. A pattern
    passed to rg with --glob would override .gitignore for whatever it
    matches: "**" would list all of an ignored node_modules.
    """
    args = ["--files", *RG_SCOPE_ARGS, "--null", "."]
    for path in stream_rg(rg, args, folder, separator=b"\0", is_cancelled=is_cancelled):
        yield path.removeprefix("./")


def _run_glob(
    root: Path,
    args: dict[str, Any],
    *,
    is_cancelled: Callable[[], bool] | None = None,
) -> str | ToolExecutionResult:
    limit = positive_int_arg(args, "limit") or DEFAULT_LIMIT
    folder, shown = resolve_search_path(
        root, str(args.get("path") or "."), files_allowed=False
    )
    pattern = str(args["pattern"]).strip()
    matches = path_filter(pattern, folder, shown)

    # Both ways of listing files share one matcher, so a pattern means the
    # same with or without rg
    rg = find_rg()
    if rg is not None:
        files = _rg_files(rg, folder, is_cancelled)
    else:
        files = walk_files(folder, is_cancelled)
    try:
        lines, cut = collect(
            (
                (display_path(root, folder / path), True)
                for path in files
                if matches(path)
            ),
            limit,
        )
    finally:
        # Stops rg as soon as there are enough results
        files.close()

    if is_cancelled is not None and is_cancelled():
        return CANCELLED
    if not lines:
        return f"No files found matching {pattern!r} in {shown}"
    if cut is not None:
        lines.append(cut_notice(cut, limit, "results"))
    return "\n".join(lines)


def make_glob_tool(root: Path) -> ToolSpec:
    """Create the glob tool specification."""
    return ToolSpec(
        name="glob",
        description=(
            "Find files by glob pattern, such as '**/*.py', '*.{ts,tsx}' or "
            "'src/**/test_*.py'. A pattern without '/' matches file names at any "
            "depth; a pattern with '/' is relative to path. An all-lowercase "
            "pattern ignores case; a leading '!' lists the files that don't match. "
            "Skips files ignored by .gitignore and includes hidden files. Lists "
            "files only; use list_dir to see a folder. "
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
