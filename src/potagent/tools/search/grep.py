"""Workspace content search tool."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Generator, Iterable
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
    smart_case,
    walk_files,
)
from potagent.tools.spec import ToolExecutionResult, ToolSpec

DEFAULT_LIMIT = 100
MAX_LINE_CHARS = 500
SNIFF_BYTES = 8 * 1024

# A match: (path relative to the searched folder, line number, line text,
# whether it is the match itself rather than a context line)
Line = tuple[str, int, str, bool]


def _show_text(text: str) -> tuple[str, bool]:
    """The line as shown, and whether it had to be cut.

    A CRLF line's "\r" is dropped; any other "\r" is shown as the text "\\r",
    since a raw one would break the output into several lines.
    """
    text = text.removesuffix("\r").replace("\r", "\\r")
    if len(text) > MAX_LINE_CHARS:
        return text[:MAX_LINE_CHARS] + " [...]", True
    return text, False


def _rg_lines(
    rg: str,
    folder: Path,
    names: list[str],
    *,
    pattern: str,
    ignore_case: bool,
    literal: bool,
    context: int,
    is_cancelled: Callable[[], bool] | None,
) -> Generator[Line, None, None]:
    """Matching lines found by ripgrep, with their context lines.

    --null puts a NUL after each path, so a ":" in a file name can't be
    mistaken for the end of it. Each line then starts with its number and
    ":" for a match or "-" for a context line.
    """
    args = [
        *RG_SCOPE_ARGS,
        "--null",
        "--line-number",
        "--with-filename",
        "--no-heading",
        "--no-context-separator",
        "--color=never",
    ]
    if ignore_case:
        args.append("--ignore-case")
    if literal:
        args.append("--fixed-strings")
    if context:
        args.append(f"--context={context}")
    args += [f"--regexp={pattern}", "--", *names]
    for record in stream_rg(rg, args, folder, is_cancelled=is_cancelled):
        path, nul, rest = record.partition("\0")
        number, is_match, text = _split_number(rest)
        # Anything else is a note from rg, such as "binary file matches"
        if nul and number:
            yield path.removeprefix("./"), number, text, is_match


def _split_number(rest: str) -> tuple[int, bool, str]:
    """The line number, whether it is a match, and the text, from "12:text"."""
    digits = len(rest) - len(rest.lstrip("0123456789"))
    if digits == 0 or digits == len(rest) or rest[digits] not in ":-":
        return 0, False, ""
    return int(rest[:digits]), rest[digits] == ":", rest[digits + 1 :]


def _is_binary(path: Path) -> bool:
    """Whether the file looks binary: a NUL byte near the start, as rg checks."""
    try:
        with path.open("rb") as fh:
            return b"\0" in fh.read(SNIFF_BYTES)
    except OSError:
        return True


def _python_lines(
    folder: Path,
    names: Iterable[str],
    *,
    regex: re.Pattern[str],
    context: int,
    is_cancelled: Callable[[], bool] | None,
) -> Generator[Line, None, None]:
    """Matching lines found without rg, with their context lines, as rg gives them."""
    for name in names:
        if is_cancelled is not None and is_cancelled():
            return
        path = folder / name
        if _is_binary(path):
            continue
        before: deque[tuple[int, str]] = deque(maxlen=context)
        after = 0
        try:
            with path.open("rb") as fh:
                # Binary mode splits on "\n" only, as rg does
                for number, raw in enumerate(fh, start=1):
                    text = raw.removesuffix(b"\n").decode("utf-8", errors="replace")
                    if regex.search(text):
                        for old_number, old_text in before:
                            yield name, old_number, old_text, False
                        before.clear()
                        yield name, number, text, True
                        after = context
                    elif after:
                        yield name, number, text, False
                        after -= 1
                    elif context:
                        before.append((number, text))
        except OSError:
            continue


def _entries(
    root: Path,
    folder: Path,
    lines: Iterable[Line],
    context: int,
    clipped: list[bool],
) -> Generator[tuple[str, bool], None, None]:
    """Output lines for collect(): pi's "path:12: text" and "path-13- text".

    A match comes as one entry together with the context lines before it, so
    a cut at the limit never leaves them without their match. The context
    lines after a match follow it on their own and don't count. clipped[0]
    is set when a line had to be cut.
    """
    before: list[str] = []
    last_path, last_number = "", 0
    for path, number, text, is_match in lines:
        shown, was_cut = _show_text(text)
        clipped[0] = clipped[0] or was_cut
        mark = ":" if is_match else "-"
        line = f"{display_path(root, folder / path)}{mark}{number}{mark} {shown}"
        if is_match:
            yield "\n".join([*before, line]), True
            before = []
            last_path, last_number = path, number
        elif path == last_path and number - last_number <= context:
            yield line, False
        else:
            before.append(line)


def _int_arg(args: dict[str, Any], name: str) -> int:
    """An optional integer argument that must be 0 or more."""
    raw = args.get(name) or 0
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be 0 or more, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{name} must be 0 or more, got {value}")
    return value


def _run_grep(
    root: Path,
    args: dict[str, Any],
    *,
    is_cancelled: Callable[[], bool] | None = None,
) -> str | ToolExecutionResult:
    pattern = str(args["pattern"])
    if not pattern:
        raise ValueError("pattern must not be empty")
    literal = bool(args.get("literal", False))
    context = _int_arg(args, "context")
    limit = positive_int_arg(args, "limit") or DEFAULT_LIMIT
    target, shown = resolve_search_path(
        root, str(args.get("path") or "."), files_allowed=True
    )
    # Smart case, as in glob; escapes such as "\S" are not capitals
    letters = pattern if literal else re.sub(r"\\.", "", pattern)
    ignore_case = bool(args.get("ignore_case", False)) or smart_case(letters)

    if target.is_dir():
        folder = target
        names: Iterable[str] | None = None
    else:
        if _is_binary(target):
            return f"{shown} is a binary file; grep skips binary files."
        folder = target.parent
        names = [target.name]
    raw_glob = str(args.get("glob") or "").strip()
    keep = path_filter(raw_glob, folder, shown, label="glob") if raw_glob else None

    rg = find_rg()
    if rg is not None:
        # The glob is checked here rather than passed to rg: rg's --glob
        # would bring back files that .gitignore excludes
        found = _rg_lines(
            rg,
            folder,
            ["."] if names is None else list(names),
            pattern=pattern,
            ignore_case=ignore_case,
            literal=literal,
            context=context,
            is_cancelled=is_cancelled,
        )
        if keep is not None:
            found = (line for line in found if keep(line[0]))
    else:
        flags = re.IGNORECASE if ignore_case else 0
        try:
            regex = re.compile(re.escape(pattern) if literal else pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex {pattern!r}: {exc}") from None
        files = walk_files(folder, is_cancelled) if names is None else iter(names)
        if keep is not None:
            files = (name for name in files if keep(name))
        found = _python_lines(
            folder, files, regex=regex, context=context, is_cancelled=is_cancelled
        )

    clipped = [False]
    try:
        lines, cut = collect(_entries(root, folder, found, context, clipped), limit)
    finally:
        # Stops rg as soon as there are enough matches
        found.close()

    if is_cancelled is not None and is_cancelled():
        return CANCELLED
    if not lines:
        return f"No matches found for {pattern!r} in {shown}"
    if clipped[0]:
        lines.append(
            f"[Some lines were cut at {MAX_LINE_CHARS} characters. Use read_file "
            "to see them in full.]"
        )
    if cut is not None:
        lines.append(cut_notice(cut, limit, "matches"))
    return "\n".join(lines)


def make_grep_tool(root: Path) -> ToolSpec:
    """Create the grep tool specification."""
    return ToolSpec(
        name="grep",
        description=(
            "Search file contents for a regex, or for plain text with literal=true. "
            "Returns matching lines as 'path:line: text', and context lines as "
            "'path-line- text'. An all-lowercase pattern ignores case; set "
            "ignore_case for a pattern with capitals. Skips binary files and files "
            "ignored by .gitignore, and includes hidden files. "
            f"Returns up to {DEFAULT_LIMIT} matches by default."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex to search for, or plain text with literal.",
                },
                "path": {
                    "type": "string",
                    "description": (
                        "File or folder to search, relative to the workspace or "
                        "absolute (default: the workspace)."
                    ),
                },
                "glob": {
                    "type": "string",
                    "description": (
                        "Only search files matching this glob, such as '*.py' or "
                        "'src/**/*.{ts,tsx}'; a leading '!' skips them instead."
                    ),
                },
                "ignore_case": {
                    "type": "boolean",
                    "description": "Ignore case even if the pattern has capitals.",
                },
                "literal": {
                    "type": "boolean",
                    "description": "Search for the pattern as plain text, not a regex.",
                },
                "context": {
                    "type": "integer",
                    "description": "Lines to show before and after each match.",
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        f"Maximum number of matches to show (default {DEFAULT_LIMIT})."
                    ),
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        handler=lambda args, **kw: _run_grep(root, args, **kw),
        supports_cancel=True,
    )
