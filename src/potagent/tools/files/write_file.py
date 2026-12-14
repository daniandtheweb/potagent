"""Workspace file writing tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from potagent.tools.common import resolve_in_workspace
from potagent.tools.spec import ToolSpec


def _run_write_file(root: Path, args: dict[str, Any]) -> str:
    raw_path = str(args["path"])
    content = str(args["content"])
    target = resolve_in_workspace(root, raw_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = content.encode("utf-8")
    target.write_bytes(raw_bytes)
    rel = target.relative_to(root).as_posix()
    line_count = len(content.splitlines()) if content else 0
    return f"Wrote {rel} ({line_count} lines, {len(raw_bytes)} bytes)"


def make_write_file_tool(root: Path) -> ToolSpec:
    """Create the workspace-scoped write_file tool specification."""
    return ToolSpec(
        name="write_file",
        description=(
            "Create or overwrite a UTF-8 file inside the workspace "
            "(creates parent directories)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path inside the workspace.",
                },
                "content": {"type": "string", "description": "Full file text."},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_write_file(root, args),
        guidelines=("Prefer edit_file for targeted changes to existing files.",),
        risk="write",
    )
