"""Surgical workspace file editing tool."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from potagent.tools.common import (
    DIFF_MAX_BYTES,
    DIFF_MAX_LINES,
    resolve_in_workspace,
    truncate_head,
)
from potagent.tools.spec import ToolSpec


def _close_match_hint(text: str, old_text: str) -> str:
    probe = next((ln.strip() for ln in old_text.splitlines() if ln.strip()), "")
    if not probe:
        return ""
    best_line = ""
    best_no = 0
    best_ratio = 0.0
    for line_no, raw_ln in enumerate(text.splitlines(), start=1):
        cand = raw_ln.strip()
        if not cand:
            continue
        if probe in cand or cand in probe:
            best_line = cand
            best_no = line_no
            best_ratio = 1.0
            break
        ratio = difflib.SequenceMatcher(None, probe, cand).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_line = cand
            best_no = line_no
    if best_ratio < 0.55 or not best_line:
        return ""
    preview = best_line if len(best_line) <= 72 else best_line[:69] + "..."
    return f" (closest line around line {best_no}: {preview!r})"


def _replace_preserving_newlines(
    raw_text: str,
    old_text: str,
    new_text: str,
    *,
    replace_all: bool,
) -> tuple[int, str]:
    """Return (match count, edited text), keeping the file's line endings."""
    limit = 0 if replace_all else 1
    crlf_count = raw_text.count("\r\n")
    if not crlf_count:
        count = raw_text.count(old_text)
        return count, raw_text.replace(old_text, new_text, -1 if replace_all else 1)

    # Match line breaks in old_text against either ending, and write new_text
    # with the endings of the text it replaces, so untouched lines keep their
    # endings and no bare LF lands in a CRLF file.
    lone_lf_count = raw_text.count("\n") - crlf_count
    dominant_nl = "\r\n" if crlf_count >= lone_lf_count else "\n"
    old_lf = old_text.replace("\r\n", "\n")
    new_lf = new_text.replace("\r\n", "\n")
    pattern = re.compile(r"\r?\n".join(re.escape(p) for p in old_lf.split("\n")))

    def _replacement(match: re.Match[str]) -> str:
        found = match.group(0)
        if "\r\n" in found:
            nl = "\r\n"
        elif "\n" in found:
            nl = "\n"
        else:
            nl = dominant_nl
        return new_lf.replace("\n", nl)

    count = len(pattern.findall(raw_text))
    return count, pattern.sub(_replacement, raw_text, count=limit)


def _run_edit_file(root: Path, args: dict[str, Any]) -> str:
    raw_path = str(args["path"])
    old_text = str(args["old_text"])
    new_text = str(args["new_text"])
    replace_all = bool(args.get("replace_all", False))
    if not old_text:
        raise ValueError("old_text must be non-empty")
    if old_text == new_text:
        raise ValueError("old_text and new_text are identical; no changes made")

    target = resolve_in_workspace(root, raw_path)
    if not target.exists():
        raise FileNotFoundError(f"File does not exist: {raw_path}")
    if not target.is_file():
        raise IsADirectoryError(f"Not a file: {raw_path}")

    rel = target.relative_to(root).as_posix()
    raw_bytes = target.read_bytes()
    if b"\x00" in raw_bytes[:8192]:
        raise ValueError(f"Cannot edit binary file: {rel}")
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File is not valid UTF-8: {rel}") from exc

    count, final_text = _replace_preserving_newlines(
        raw_text, old_text, new_text, replace_all=replace_all
    )
    if count == 0:
        hint = _close_match_hint(raw_text, old_text)
        raise ValueError(
            f"old_text not found in {raw_path}{hint}. "
            "Call read_file to verify exact text."
        )
    if count > 1 and not replace_all:
        raise ValueError(
            f"old_text matched {count} times in {raw_path}; "
            "provide more context or set replace_all=true"
        )

    replaced = count if replace_all else 1
    target.write_bytes(final_text.encode("utf-8"))

    diff_lines = list(
        difflib.unified_diff(
            raw_text.splitlines(),
            final_text.splitlines(),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            n=2,
            lineterm="",
        )
    )
    kept_diff, diff_trunc, omitted = truncate_head(
        diff_lines,
        max_lines=DIFF_MAX_LINES,
        max_bytes=DIFF_MAX_BYTES,
    )
    header = f"Edited {rel} ({replaced} replacement(s))"
    if not kept_diff:
        return header
    out = [header, *kept_diff]
    if diff_trunc:
        out.append(f"... [diff truncated: {omitted} more lines]")
    return "\n".join(out)


def make_edit_file_tool(root: Path) -> ToolSpec:
    """Create the workspace-scoped edit_file tool specification."""
    return ToolSpec(
        name="edit_file",
        description=(
            "Surgically replace exact text in an existing workspace file and "
            "return a unified diff. Fails if old_text is missing, identical, "
            "or ambiguous unless replace_all=true."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path inside the workspace.",
                },
                "old_text": {
                    "type": "string",
                    "description": (
                        "Exact existing text to replace (include surrounding "
                        "context to match uniquely)."
                    ),
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text.",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace all occurrences (default false).",
                },
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_edit_file(root, args),
        risk="write",
    )
