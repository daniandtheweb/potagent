"""Workspace file writing tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from potagent.tools.paths import display_path, resolve_path
from potagent.tools.spec import ToolSpec

# The JSON names of the types a model can send instead of a string
_JSON_TYPES = {
    list: "an array",
    dict: "an object",
    bool: "a boolean",
    type(None): "null",
}


def _count_lines(data: bytes) -> int:
    """The number of lines as read_file counts them: split on "\n" only."""
    lines = data.count(b"\n")
    if data and not data.endswith(b"\n"):
        lines += 1
    return lines


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _run_write_file(root: Path, args: dict[str, Any]) -> str:
    raw_path = str(args["path"])
    content = args["content"]
    if not isinstance(content, str):
        kind = _JSON_TYPES.get(type(content), "a number")
        raise TypeError(f"content must be a string, not {kind}.")

    path = resolve_path(root, raw_path)
    shown = display_path(root, path)
    if path.is_dir():
        raise IsADirectoryError(f"{shown} is a directory.")
    if path.exists() and not path.is_file():
        raise ValueError(f"{shown} is not a regular file.")
    # A file where a folder should be would fail mkdir with a cryptic error
    for parent in path.parents:
        if parent.exists():
            if not parent.is_dir():
                raise NotADirectoryError(
                    f"Cannot create {shown}: {display_path(root, parent)} is a file, "
                    "not a folder."
                )
            break

    old_lines = _count_lines(path.read_bytes()) if path.exists() else None
    data = content.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    lines = _plural(_count_lines(data), "line")
    details = f"{lines}, {_plural(len(data), 'byte')}"
    if old_lines is None:
        return f"Created {shown} ({details})"
    return f"Overwrote {shown} ({details}; it had {_plural(old_lines, 'line')})"


def make_write_file_tool(root: Path) -> ToolSpec:
    """Create the write_file tool specification."""
    return ToolSpec(
        name="write_file",
        description=(
            "Create a file, or overwrite it if it exists, with the given content. "
            "Missing parent folders are created. Use edit_file to change part of "
            "an existing file."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "File to write, relative to the workspace or absolute."
                    ),
                },
                "content": {
                    "type": "string",
                    "description": "The whole content of the file.",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_write_file(root, args),
        guidelines=("Prefer edit_file for targeted changes to existing files.",),
        risk="write",
    )
