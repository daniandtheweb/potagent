"""Workspace file editing tool."""

from __future__ import annotations

import bisect
import difflib
import re
from pathlib import Path
from typing import Any

from potagent.tools.files.edit_match import find, miss_hint
from potagent.tools.paths import display_path, missing_path_message, resolve_path
from potagent.tools.spec import ToolSpec

BOM = chr(0xFEFF)
DIFF_CONTEXT = 2
DIFF_MAX_LINES = 50
DIFF_MAX_BYTES = 4 * 1024
DIFF_LINE_CHARS = 500


def _read_text(path: Path, shown: str) -> str:
    """The file's text, or an error saying why edit_file can't change it."""
    data = path.read_bytes()
    if b"\0" in data:
        raise ValueError(f"Cannot edit binary file {shown}")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(
            f"Cannot edit {shown}: it is not valid UTF-8. Use write_file to replace "
            "it, or run_shell to change it."
        ) from None


def _line_ending(region: str, text: str) -> str:
    """The line ending for new lines: the region's own, else the file's usual one."""
    crlf = region.count("\r\n")
    lf = region.count("\n") - crlf
    if crlf and not lf:
        return "\r\n"
    if lf and not crlf:
        return "\n"
    crlf = text.count("\r\n")
    return "\r\n" if crlf > text.count("\n") - crlf else "\n"


def _lines(text: str) -> list[str]:
    """The text's lines as read_file numbers them: split on "\n" only."""
    lines = text.split("\n")
    # The final newline ends the last line; it doesn't start another one
    if lines[-1] == "":
        lines.pop()
    return lines


def _diff(before: str, after: str) -> str:
    """A unified diff with line numbers as read_file shows them, cut to a small size."""
    lines = difflib.unified_diff(
        _lines(before), _lines(after), n=DIFF_CONTEXT, lineterm=""
    )
    shown: list[str] = []
    used_bytes = 0
    # The first two lines are the "---" and "+++" file names
    for index, line in enumerate(list(lines)[2:]):
        if len(line) > DIFF_LINE_CHARS:
            line = line[:DIFF_LINE_CHARS] + " [...]"
        used_bytes += len(line.encode("utf-8")) + 1
        if index == DIFF_MAX_LINES or used_bytes > DIFF_MAX_BYTES:
            shown.append("[Diff cut short. Use read_file to check the rest.]")
            break
        shown.append(line)
    return "\n".join(shown)


def _run_edit_file(root: Path, args: dict[str, Any]) -> str:
    raw_path = str(args["path"])
    # Line breaks are matched as "\n"; the file's own endings are kept
    old_string = str(args["old_string"]).replace("\r\n", "\n")
    new_string = str(args["new_string"]).replace("\r\n", "\n")
    replace_all = bool(args.get("replace_all", False))
    if not old_string:
        raise ValueError(
            "old_string must not be empty. Use write_file to create or overwrite "
            "a file."
        )
    if old_string == new_string:
        raise ValueError(
            "No changes to apply: old_string and new_string are identical."
        )

    path = resolve_path(root, raw_path)
    shown = display_path(root, path)
    if not path.exists():
        raise FileNotFoundError(missing_path_message(root, raw_path))
    if path.is_dir():
        raise IsADirectoryError(f"{shown} is a directory; edit_file changes files.")
    if not path.is_file():
        raise ValueError(f"{shown} is not a regular file.")

    text = _read_text(path, shown)
    # read_file doesn't show a BOM, so old_string can't contain one
    bom = BOM if text.startswith(BOM) else ""
    text = text.removeprefix(bom)

    # Matching happens on the text as read_file shows it, with "\n" endings.
    # Each CRLF there is one character shorter; these are the places where a
    # "\r" was dropped, to turn offsets back into ones in the file.
    view = text.replace("\r\n", "\n")
    dropped = [
        match.start() - count for count, match in enumerate(re.finditer("\r\n", text))
    ]

    def in_file(offset: int) -> int:
        return offset + bisect.bisect_left(dropped, offset)

    found = find(view, old_string, new_string)
    if found is None:
        hint = miss_hint(view, old_string, new_string)
        message = (
            f"Could not find old_string in {shown}. It must match the file exactly, "
            "including indentation."
        )
        raise ValueError(message + (f"\n\n{hint}" if hint else ""))
    if len(found.spans) > 1 and not replace_all:
        raise ValueError(
            f"old_string matches {len(found.spans)} times in {shown}. Add more "
            "surrounding lines to make it unique, or set replace_all to replace "
            "every match."
        )

    spans = found.spans if replace_all else found.spans[:1]
    parts = []
    position = 0
    for start, end in spans:
        start, end = in_file(start), in_file(end)
        ending = _line_ending(text[start:end], text)
        parts += [text[position:start], found.new_string.replace("\n", ending)]
        position = end
    parts.append(text[position:])
    edited = "".join(parts)
    if edited == text:
        raise ValueError(f"No changes to apply: the edit leaves {shown} unchanged.")
    path.write_bytes((bom + edited).encode("utf-8"))

    count = len(spans)
    details = [f"{count} replacement{'' if count == 1 else 's'}"]
    details += [f"matched {note}" for note in found.notes]
    header = f"Edited {shown} ({', '.join(details)})"
    diff = _diff(view, edited.replace("\r\n", "\n"))
    return f"{header}\n{diff}"


def make_edit_file_tool(root: Path) -> ToolSpec:
    """Create the edit_file tool specification."""
    return ToolSpec(
        name="edit_file",
        description=(
            "Edit a file by replacing old_string with new_string. Copy old_string "
            "from read_file output with its exact indentation, but without the "
            "'12: ' line-number prefix. old_string must match one place in the "
            "file; add surrounding lines to make it unique, or set replace_all to "
            "change every match. Typographic quotes, dashes and spaces, and "
            "trailing whitespace, are forgiven if there's no exact match. The "
            "file's line endings are kept. Returns a diff of the change."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "File to edit, relative to the workspace or absolute."
                    ),
                },
                "old_string": {
                    "type": "string",
                    "description": "Exact text to replace.",
                },
                "new_string": {
                    "type": "string",
                    "description": "Text to replace it with.",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace every match of old_string (default false).",
                },
            },
            "required": ["path", "old_string", "new_string"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_edit_file(root, args),
        risk="write",
    )
