"""Workspace file reading tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from potagent.images import format_image_size, load_image_file, sniff_image_mime
from potagent.tools.common import (
    READ_MAX_BYTES,
    READ_MAX_LINES,
    is_binary_bytes,
    resolve_in_workspace,
    truncate_head,
)
from potagent.tools.spec import ToolExecutionResult, ToolSpec


def _run_read_file(root: Path, args: dict[str, Any]) -> str | ToolExecutionResult:
    raw_path = str(args["path"])
    target = resolve_in_workspace(root, raw_path)
    if not target.exists():
        raise FileNotFoundError(f"File does not exist: {raw_path}")
    if not target.is_file():
        raise IsADirectoryError(f"Not a file: {raw_path}")

    rel = target.relative_to(root).as_posix()
    with target.open("rb") as fh:
        head_bytes = fh.read(8192)
    if sniff_image_mime(head_bytes) is not None:
        # An image is shown to the model itself; the text only names it
        image = load_image_file(target)
        size = format_image_size(image.size)
        return ToolExecutionResult(
            output=f"[image {rel}: {image.mime}, {size}]", images=(image,)
        )
    if is_binary_bytes(head_bytes):
        size = target.stat().st_size
        raise ValueError(f"Cannot read binary file {rel} ({size:,} bytes).")

    start_line = max(1, int(args.get("start_line") or 1))
    end_raw = args.get("end_line")
    end_line = int(end_raw) if end_raw is not None else None
    if end_line is not None and end_line < start_line:
        raise ValueError("end_line must be >= start_line")

    text = target.read_text(encoding="utf-8", errors="replace")
    all_lines = text.splitlines()
    total_lines = len(all_lines)
    if total_lines == 0:
        return "(empty file)"
    if start_line > total_lines:
        raise ValueError(
            f"start_line {start_line} exceeds file length "
            f"({total_lines} lines in {rel})"
        )

    selected = all_lines[start_line - 1 : end_line]
    numbered = [f"{ln}: {line}" for ln, line in enumerate(selected, start=start_line)]
    kept, was_truncated, _omitted = truncate_head(
        numbered,
        max_lines=READ_MAX_LINES,
        max_bytes=READ_MAX_BYTES,
    )
    last_shown = start_line + len(kept) - 1
    out = list(kept)
    if was_truncated:
        out.append(
            f"... [truncated: showing lines {start_line}-{last_shown} of "
            f"{total_lines}; pass start_line={last_shown + 1} to continue]"
        )
    elif start_line > 1 or last_shown < total_lines:
        cont = (
            f"; pass start_line={last_shown + 1} to continue]"
            if last_shown < total_lines
            else "]"
        )
        out.append(f"[lines {start_line}-{last_shown} of {total_lines}{cont}")
    return "\n".join(out)


def make_read_file_tool(root: Path) -> ToolSpec:
    """Create the workspace-scoped read_file tool specification."""
    return ToolSpec(
        name="read_file",
        description=(
            "Read line-numbered UTF-8 file contents (rejects binaries; caps "
            "long outputs with a continuation start_line hint), or view a "
            "PNG, JPEG, GIF or BMP image. Prefer this over run_shell with "
            "cat/head/tail."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path inside the workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based start line (default 1).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Inclusive 1-based end line (optional).",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_read_file(root, args),
    )
