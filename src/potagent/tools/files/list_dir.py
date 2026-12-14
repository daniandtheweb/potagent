"""Workspace directory listing tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from potagent.tools.common import resolve_in_workspace
from potagent.tools.spec import ToolSpec


def _run_list_dir(root: Path, args: dict[str, Any]) -> str:
    raw_path = str(args.get("path") or ".")
    max_entries = max(1, int(args.get("max_entries") or 200))
    target = resolve_in_workspace(root, raw_path)
    if not target.exists():
        raise FileNotFoundError(f"Directory does not exist: {raw_path}")
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {raw_path}")

    entries = sorted(
        target.iterdir(),
        key=lambda p: (not p.is_dir(), p.name.lower()),
    )
    shown = entries[:max_entries]
    lines = [f"{p.name}/" if p.is_dir() else p.name for p in shown]
    if len(entries) > max_entries:
        lines.append(f"... (+{len(entries) - max_entries} more entries)")
    return "\n".join(lines) if lines else "(empty directory)"


def make_list_dir_tool(root: Path) -> ToolSpec:
    """Create the workspace-scoped list_dir tool specification."""
    return ToolSpec(
        name="list_dir",
        description=(
            "List files and subdirectories inside the workspace "
            "(directory names end with '/')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Directory path relative to workspace "
                        "(or inside workspace; default '.')."
                    ),
                },
                "max_entries": {
                    "type": "integer",
                    "description": "Maximum entries to return (default 200).",
                },
            },
            "additionalProperties": False,
        },
        handler=lambda args: _run_list_dir(root, args),
    )
