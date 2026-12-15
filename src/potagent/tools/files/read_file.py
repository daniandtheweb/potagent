"""Workspace file reading tool."""

from __future__ import annotations

import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

from potagent.images import (
    format_image_size,
    image_dimensions,
    load_image_file,
    sniff_image_mime,
    sniff_unsupported_media,
)
from potagent.tools.paths import display_path, missing_path_message, resolve_path
from potagent.tools.spec import ToolExecutionResult, ToolSpec

# The same page size as pi and opencode
MAX_LINES = 2_000
MAX_BYTES = 50 * 1024
# Enough to tell images, binaries and text apart
SNIFF_BYTES = 8 * 1024
# A JPEG can keep its size after tens of KB of metadata
IMAGE_HEADER_BYTES = 256 * 1024
CHUNK_BYTES = 1024 * 1024
BOM = b"\xef\xbb\xbf"


class _BinaryFileError(Exception):
    """Raised when a NUL byte turns up in the lines being read."""


def _format_size(n_bytes: int) -> str:
    """A size for a notice, such as "512 B", "50 KB" or "1.2 MB"."""
    if n_bytes < 1024:
        return f"{n_bytes} B"
    if n_bytes < 1024 * 1024:
        return f"{n_bytes // 1024} KB"
    return f"{n_bytes / (1024 * 1024):.1f} MB"


def _positive_int(args: dict[str, Any], name: str) -> int | None:
    """An optional integer argument that must be 1 or more."""
    raw = args.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _lines(fh: BinaryIO) -> Iterator[tuple[bytes, int]]:
    """Each line of the file, without its line ending, and its size in bytes.

    Lines are split on "\\n" only, so line numbers match ripgrep's and
    editors'. At most MAX_BYTES + 1 bytes of a line are kept, so one huge
    line never sits in memory whole; its size still counts all of it.
    """
    while line := fh.readline(MAX_BYTES + 1):
        if b"\x00" in line:
            raise _BinaryFileError
        size = len(line)
        rest = line
        while not rest.endswith(b"\n"):
            rest = fh.readline(CHUNK_BYTES)
            if not rest:
                break
            if b"\x00" in rest:
                raise _BinaryFileError
            size += len(rest)
        if rest.endswith(b"\n"):
            size -= 1
            line = line.removesuffix(b"\n")
        if line.endswith(b"\r"):
            line = line[:-1]
            size -= 1
        yield line, size


def _count_lines(fh: BinaryIO) -> int:
    """The lines left in the file, read in large chunks without splitting them.

    The whole file is read either way, so a NUL byte anywhere in it is found.
    """
    count = 0
    last = b"\n"
    while chunk := fh.read(CHUNK_BYTES):
        if b"\x00" in chunk:
            raise _BinaryFileError
        count += chunk.count(b"\n")
        last = chunk[-1:]
    # A last line without a newline still counts
    return count + (last != b"\n")


def _read_image(target: Path, shown: str, header: bytes) -> ToolExecutionResult:
    """An image, shown to the model itself; the text only describes it."""
    image = load_image_file(target)
    details = [image.mime]
    if (size := image_dimensions(header)) is not None:
        details.append(f"{size[0]}x{size[1]}")
    details.append(format_image_size(image.size))
    return ToolExecutionResult(
        output=f"[image {shown}: {', '.join(details)}]", images=(image,)
    )


def _read_text(fh: BinaryIO, shown: str, offset: int, limit: int) -> str:
    """One page of a text file, line-numbered, with a notice when more is left."""
    page: list[str] = []
    page_bytes = 0
    first_size = 0
    valid_utf8 = True
    line_no = 0
    stopped_early = False

    for raw, size in _lines(fh):
        line_no += 1
        if line_no < offset:
            continue
        if line_no == 1:
            raw = raw.removeprefix(BOM)
        if not page:
            first_size = size
        # The first line is shown unless it is over the limit on its own
        if (not page and size > MAX_BYTES) or (
            page and (len(page) >= limit or page_bytes + size + 1 > MAX_BYTES)
        ):
            stopped_early = True
            break
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            valid_utf8 = False
            text = raw.decode("utf-8", errors="replace")
        page.append(f"{line_no}: {text}")
        page_bytes += size + 1

    total = line_no + (_count_lines(fh) if stopped_early else 0)
    if total == 0:
        return "(empty file)"
    if offset > total:
        raise ValueError(
            f"offset {offset} is beyond the end of {shown} ({total} lines)"
        )

    if not page:
        notice = (
            f"[Line {offset} is {_format_size(first_size)}, over the "
            f"{_format_size(MAX_BYTES)} limit."
        )
        # The command goes last so no sentence punctuation sticks to it
        if offset < total:
            notice += f" Use offset={offset + 1} to continue past it."
        command = f"sed -n '{offset}p' {shlex.quote(shown)} | head -c {MAX_BYTES}"
        return f"{notice} To see part of it, use run_shell: {command}]"

    out: list[str] = []
    if not valid_utf8:
        out.append(
            f"[{shown} is not valid UTF-8: invalid bytes are shown as U+FFFD, "
            "and edit_file can't change this file.]"
        )
    out.extend(page)
    last = offset + len(page) - 1
    if last < total:
        out.append(
            f"[Showing lines {offset}-{last} of {total}. "
            f"Use offset={last + 1} to continue.]"
        )
    return "\n".join(out)


def _run_read_file(root: Path, args: dict[str, Any]) -> str | ToolExecutionResult:
    raw_path = str(args["path"])
    offset = _positive_int(args, "offset") or 1
    limit = min(_positive_int(args, "limit") or MAX_LINES, MAX_LINES)

    target = resolve_path(root, raw_path)
    shown = display_path(root, target)
    if not target.exists():
        raise FileNotFoundError(missing_path_message(root, raw_path))
    if target.is_dir():
        raise IsADirectoryError(f"{shown} is a directory; use list_dir to list it.")
    if not target.is_file():
        raise ValueError(f"Cannot read {shown}: not a regular file.")

    binary_error = ValueError(
        f"Cannot read binary file {shown} ({target.stat().st_size:,} bytes)"
    )
    with target.open("rb") as fh:
        head = fh.read(SNIFF_BYTES)
        if sniff_image_mime(head) is not None:
            header = head + fh.read(IMAGE_HEADER_BYTES - len(head))
            return _read_image(target, shown, header)
        if (kind := sniff_unsupported_media(head)) is not None:
            raise ValueError(
                f"Cannot read {shown}: it is a {kind}, which llama.cpp can't "
                "read. Supported images are PNG, JPEG, GIF and BMP."
            )
        if b"\x00" in head:
            raise binary_error
        fh.seek(0)
        try:
            return _read_text(fh, shown, offset, limit)
        except _BinaryFileError:
            raise binary_error from None


def make_read_file_tool(root: Path) -> ToolSpec:
    """Create the read_file tool specification."""
    return ToolSpec(
        name="read_file",
        description=(
            "Read a text file, or view a PNG, JPEG, GIF or BMP image. Each text "
            "line is prefixed with its 1-based line number as '<line>: '; the "
            "prefix is not part of the file, so never include it in edit_file "
            f"text. Output is limited to {MAX_LINES} lines or "
            f"{MAX_BYTES // 1024} KB, whichever comes first; use offset and "
            "limit to read long files in parts."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Path to the file, relative to the workspace or absolute."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": "Line number to start reading from (1-based).",
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        f"Maximum number of lines to read (up to {MAX_LINES})."
                    ),
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_read_file(root, args),
        guidelines=("Use read_file to view files instead of cat, head or sed.",),
    )
