"""Workspace folder listing tool."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from potagent.tools.common import positive_int_arg
from potagent.tools.paths import display_path, missing_path_message, resolve_path
from potagent.tools.spec import ToolSpec

DEFAULT_LIMIT = 500
MAX_BYTES = 50 * 1024


def _entry_line(entry: os.DirEntry[str]) -> str:
    """The entry's name, with "/" for a folder and its target for a symlink."""
    name = entry.name + ("/" if entry.is_dir() else "")
    if entry.is_symlink():
        # Without the target a link looks like a real file or folder
        return f"{name} -> {os.readlink(entry.path)}"
    return name


def _run_list_dir(root: Path, args: dict[str, Any]) -> str:
    raw_path = str(args.get("path") or ".")
    limit = positive_int_arg(args, "limit") or DEFAULT_LIMIT

    folder = resolve_path(root, raw_path)
    shown = display_path(root, folder)
    if not folder.exists():
        raise FileNotFoundError(missing_path_message(root, raw_path))
    if folder.is_file():
        raise NotADirectoryError(f"{shown} is a file; use read_file to read it.")
    if not folder.is_dir():
        raise NotADirectoryError(f"{shown} is not a folder.")
    try:
        with os.scandir(folder) as scan:
            entries = list(scan)
    except PermissionError:
        raise PermissionError(f"Cannot list {shown}: permission denied.") from None
    except OSError as exc:
        raise OSError(f"Cannot list {shown}: {exc.strerror}.") from None
    if not entries:
        return f"{shown} is empty."

    # Folders first, then files, each alphabetical ignoring case
    entries.sort(key=lambda e: (not e.is_dir(), e.name.lower(), e.name))
    lines: list[str] = []
    used_bytes = 0
    for entry in entries:
        line = _entry_line(entry)
        used_bytes += len(line.encode("utf-8", errors="replace")) + 1
        if len(lines) == limit:
            lines.append(
                f"[{limit} entries limit reached. Use limit={limit * 2}, or glob to "
                "find specific files.]"
            )
            break
        if used_bytes > MAX_BYTES:
            lines.append(
                f"[{MAX_BYTES // 1024} KB limit reached. Use glob to find specific "
                "files.]"
            )
            break
        lines.append(line)
    return "\n".join(lines)


def make_list_dir_tool(root: Path) -> ToolSpec:
    """Create the list_dir tool specification."""
    return ToolSpec(
        name="list_dir",
        description=(
            "List a folder's entries: folders first, marked with '/', then files, "
            "including hidden ones. Symlinks show their target as 'name -> target'. "
            f"Returns up to {DEFAULT_LIMIT} entries by default."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Folder to list, relative to the workspace or absolute "
                        "(default: the workspace)."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        f"Maximum number of entries to show (default {DEFAULT_LIMIT})."
                    ),
                },
            },
            "additionalProperties": False,
        },
        handler=lambda args: _run_list_dir(root, args),
    )
