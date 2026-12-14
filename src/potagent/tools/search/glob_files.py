"""Workspace file-globbing tool."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from potagent.tools.common import (
    DEFAULT_IGNORE_DIRS,
    SEARCH_MAX_BYTES,
    matches_glob,
    resolve_in_workspace,
    truncate_head,
)
from potagent.tools.spec import ToolSpec


def _run_glob(root: Path, args: dict[str, Any]) -> str:
    pattern = str(args["pattern"]).strip()
    if not pattern:
        raise ValueError("pattern must be non-empty")
    raw_path = str(args.get("path") or ".")
    max_results = min(max(1, int(args.get("max_results") or 200)), 1000)
    target = resolve_in_workspace(root, raw_path)
    if not target.exists():
        raise FileNotFoundError(f"Directory does not exist: {raw_path}")
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {raw_path}")

    matches: list[str] = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_IGNORE_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root).as_posix()
            # Accept patterns written relative to the workspace root or to
            # the requested base directory.
            if matches_glob(rel, pattern) or (
                target != root
                and matches_glob(fpath.relative_to(target).as_posix(), pattern)
            ):
                matches.append(rel)

    if not matches:
        return "(no matching files)"
    shown = matches[:max_results]
    kept, was_trunc, _om = truncate_head(
        shown,
        max_lines=max_results,
        max_bytes=SEARCH_MAX_BYTES,
    )
    remaining = len(matches) - len(kept)
    if remaining > 0 or was_trunc:
        kept.append(f"... (+{remaining} more matches)")
    return "\n".join(kept)


def make_glob_tool(root: Path) -> ToolSpec:
    """Create the workspace-scoped glob tool specification."""
    return ToolSpec(
        name="glob",
        description=(
            "Find workspace files matching a glob pattern (e.g. '**/*.py'), "
            "skipping .git, node_modules, .venv, and build artifacts."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern such as '**/*.py' or 'src/*.ts'.",
                },
                "path": {
                    "type": "string",
                    "description": "Base directory inside workspace (default '.').",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum file paths to return (default 200).",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_glob(root, args),
    )
