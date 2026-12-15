"""ANSI color constants, display-width measurement, wrapping, and clipboard I/O."""

from __future__ import annotations

import base64
import contextlib
import functools
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import urllib.parse
from collections.abc import Iterator
from typing import TextIO

from potagent.images import MAX_IMAGE_BYTES

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_TOKEN_RE = re.compile(r"(\x1b\[[0-9;?]*[ -/]*[@-~])")

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
ITALIC = "\033[3m"
UNDERLINE = "\033[4m"
REV_ON = "\033[7m"
REV_OFF = "\033[27m"
STRIKE = "\033[9m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
GRAY = "\033[90m"
BOLD_ITALIC = "\033[1;3m"
USER_FG = "\033[38;5;231m"
USER_BG = "\033[48;5;237m"

CHAT_LEFT_PAD = 2
# U+FE0F asks for the emoji form of the character before it
EMOJI_SELECTOR = "\ufe0f"
USER_MARKER = "❱"
ASSISTANT_MARKER = "●"
SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def format_compact_tokens(count: int) -> str:
    """Format a token count compactly (e.g. 12.4k or 1.2M)."""

    def _scaled(value: float) -> str:
        return f"{value:.1f}".rstrip("0").rstrip(".")

    # Pick the unit after rounding, so 999,950 reads "1M" rather than "1000k".
    if count >= 1_000 and round(count / 1_000, 1) < 1_000:
        return _scaled(count / 1_000) + "k"
    if count >= 1_000:
        return _scaled(count / 1_000_000) + "M"
    return str(count)


def format_elapsed(seconds: float) -> str:
    """Format an elapsed duration in seconds cleanly for footers and activity."""
    secs = max(0.0, seconds)
    # Compare the rounded value, so 59.96 reads "1m 0s" rather than "60.0s".
    if round(secs, 1) < 60.0:
        return f"{secs:.1f}s"
    mins, rem = divmod(round(secs), 60)
    if mins < 60:
        return f"{mins}m {rem}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins}m {rem}s"


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI escape sequences from text."""
    return _ANSI_RE.sub("", text)


def char_width(ch: str) -> int:
    """Return terminal display width of a single Unicode character."""
    if not ch:
        return 0
    code = ord(ch)
    if 32 <= code < 127:
        return 1
    if code < 32 or unicodedata.combining(ch):
        return 0
    # Non-spacing and enclosing marks have combining class 0 in many scripts
    # (Thai, Devanagari vowel signs, variation selectors) but take no cell.
    if unicodedata.category(ch) in ("Cf", "Mn", "Me"):
        return 0
    if 0x1F3FB <= code <= 0x1F3FF:  # emoji skin-tone modifiers
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def iter_cells(text: str) -> Iterator[tuple[str, int]]:
    """
    Each character of text with the cells it takes on screen. Unlike
    char_width it knows what comes before: an emoji variation selector
    makes a narrow character two cells wide, and is counted as the second
    one. Counting a cell too few would let a full row spill onto the next
    line.
    """
    prev_w = 0
    for ch in text:
        if ch == EMOJI_SELECTOR:
            width = 1 if prev_w == 1 else 0
            prev_w = 0
        else:
            width = prev_w = char_width(ch)
        yield ch, width


def expand_tabs_ansi(text: str, tabsize: int = 4) -> str:
    """Expand tabs to spaces at tabsize stops while ignoring ANSI CSI sequences."""
    if "\t" not in text:
        return text
    step = max(1, tabsize)
    out: list[str] = []
    col = 0
    for token in _TOKEN_RE.split(text):
        if not token:
            continue
        if token.startswith("\x1b["):
            out.append(token)
            continue
        for ch, width in iter_cells(token):
            if ch == "\n":
                out.append(ch)
                col = 0
            elif ch == "\t":
                spaces = step - (col % step)
                out.append(" " * spaces)
                col += spaces
            else:
                out.append(ch)
                col += width
    return "".join(out)


def display_width(text: str) -> int:
    """Return terminal display width of text ignoring ANSI sequences."""
    if not text:
        return 0
    if "\t" in text:
        text = expand_tabs_ansi(text)
    plain = strip_ansi(text) if "\x1b" in text else text
    if plain.isascii() and plain.isprintable():
        return len(plain)
    if EMOJI_SELECTOR in plain:
        return sum(width for _, width in iter_cells(plain))
    return sum(char_width(ch) for ch in plain)


def truncate_display(text: str, max_width: int, suffix: str = "…") -> str:
    """Truncate text, ANSI-styled or plain, to at most max_width display cells."""
    if max_width <= 0:
        return ""
    if "\t" in text:
        text = expand_tabs_ansi(text)
    if display_width(text) <= max_width:
        return text
    suffix_w = display_width(suffix) if max_width > 1 else 0
    limit = max(0, max_width - suffix_w)
    out: list[str] = []
    acc = 0
    has_ansi = False
    stopped = False

    for token in _TOKEN_RE.split(text):
        if not token:
            continue
        if token.startswith("\x1b["):
            has_ansi = True
            out.append(token)
            continue
        for ch, w in iter_cells(token):
            if acc + w > limit:
                stopped = True
                break
            out.append(ch)
            acc += w
        if stopped:
            break

    if suffix_w and stopped:
        out.append(suffix)
    if has_ansi:
        out.append(RESET)
    return "".join(out)


def pad_display(text: str, target_width: int) -> str:
    """Pad text (which may contain ANSI escapes) with trailing spaces."""
    if "\t" in text:
        text = expand_tabs_ansi(text)
    pad = max(0, target_width - display_width(text))
    return text + (" " * pad)


def _row_pieces(line: str) -> list[tuple[str, int, int, str]]:
    """
    The pieces of a styled row as (text, start, end, colours before it):
    a character and the columns it covers, or an escape code, which covers
    none. Zero-width characters are joined to the character before them,
    so the two are kept or dropped together.
    """
    pieces: list[tuple[str, int, int, str]] = []
    cur = 0
    active_sgr = ""
    for token in _TOKEN_RE.split(line):
        if not token:
            continue
        if token.startswith("\x1b["):
            pieces.append((token, cur, cur, active_sgr))
            if token.endswith("m"):
                is_reset = token in ("\x1b[0m", "\x1b[m")
                active_sgr = "" if is_reset else active_sgr + token
            continue
        for ch, width in iter_cells(token):
            prev = pieces[-1] if pieces else None
            if width == 0 and prev is not None and prev[2] > prev[1]:
                pieces[-1] = (prev[0] + ch, prev[1], prev[2], prev[3])
                continue
            pieces.append((ch, cur, cur + width, active_sgr))
            cur += width
    return pieces


def overlay_cells(line: str, col: int, box_line: str, cols: int) -> str:
    """
    The styled row line with box_line drawn over it from display column col.
    The row's own colours carry on after the box, and the result is never
    wider than cols.
    """
    col = max(0, min(col, cols))
    if "\t" in box_line:
        box_line = expand_tabs_ansi(box_line)
    if display_width(box_line) > cols - col:
        box_line = truncate_display(box_line, cols - col, suffix="")
    box_end = col + display_width(box_line)

    pieces = _row_pieces(expand_tabs_ansi(line))
    left: list[str] = []
    right: list[str] = []
    for text, start, end, sgr in pieces:
        # A wide character cut by an edge of the box leaves spaces where its
        # uncovered half was, never half a character.
        if start < col:
            left.append(text if end <= col else " " * (col - start))
        if start < box_end < end:
            text = " " * (min(end, cols) - box_end)
        elif start < box_end or (end > start and end > cols):
            continue
        if not right:
            # Start in the colour the row had where the box ends.
            right.append(sgr)
        right.append(text)

    row_w = pieces[-1][2] if pieces else 0
    if row_w < col:
        left.append(" " * (col - row_w))
    return "".join(left) + RESET + box_line + RESET + "".join(right)


def _flush_at_last_space(
    buf: list[tuple[str, int, str]],
    last_space: int,
    out: list[str],
) -> tuple[list[tuple[str, int, str]], int, int | None]:
    head = buf[:last_space]
    tail = buf[last_space + 1 :]
    head_sgr = head[-1][2] if head else ""
    line_str = "".join(frag for frag, _, _ in head)
    if head_sgr:
        line_str += RESET
    out.append(line_str)
    new_buf = ([(head_sgr, 0, head_sgr)] if head_sgr else []) + tail
    new_col = sum(w for _, w, _ in new_buf)
    new_last_space: int | None = None
    for pos, (frag, _, _) in enumerate(new_buf):
        if frag == " ":
            new_last_space = pos
    return new_buf, new_col, new_last_space


def _flush_hard_break(
    buf: list[tuple[str, int, str]],
    active_sgr: str,
    out: list[str],
) -> list[tuple[str, int, str]]:
    line_str = "".join(frag for frag, _, _ in buf)
    if active_sgr:
        line_str += RESET
    out.append(line_str)
    return [(active_sgr, 0, active_sgr)] if active_sgr else []


def _has_non_space_head(
    buf: list[tuple[str, int, str]], last_space: int | None
) -> bool:
    if last_space is None:
        return False
    return any(w > 0 and frag != " " for frag, w, _ in buf[:last_space])


def _wrap_line_word(line: str, limit: int) -> list[str]:
    line = expand_tabs_ansi(line)
    if not line or display_width(line) <= limit:
        return [line]

    out: list[str] = []
    buf: list[tuple[str, int, str]] = []
    col = 0
    active_sgr = ""
    last_space: int | None = None
    did_wrap = False

    for token in _TOKEN_RE.split(line):
        if not token:
            continue
        if token.startswith("\x1b["):
            if token.endswith("m"):
                active_sgr = (
                    "" if token in ("\x1b[0m", "\x1b[m") else active_sgr + token
                )
            buf.append((token, 0, active_sgr))
            continue

        for ch, cw in iter_cells(token):
            if did_wrap and col == 0 and ch == " ":
                continue
            if col + cw > limit and any(w > 0 for _, w, _ in buf):
                if ch != " " and _has_non_space_head(buf, last_space):
                    assert last_space is not None
                    buf, col, last_space = _flush_at_last_space(buf, last_space, out)
                    did_wrap = True
                if col + cw > limit and any(w > 0 for _, w, _ in buf):
                    buf = _flush_hard_break(buf, active_sgr, out)
                    col = 0
                    last_space = None
                    did_wrap = True
                    if ch == " ":
                        continue
            if ch == " ":
                last_space = len(buf)
            buf.append((ch, cw, active_sgr))
            col += cw

    if buf:
        out.append("".join(frag for frag, _, _ in buf))
    return out or [""]


@functools.lru_cache(maxsize=4096)
def _wrap_line_word_cached(line: str, limit: int) -> tuple[str, ...]:
    return tuple(_wrap_line_word(line, limit))


def wrap_ansi_lines(lines: list[str], width: int) -> list[str]:
    """Wrap ANSI-styled lines to <= width cells on word boundaries."""
    limit = max(1, width)
    wrapped: list[str] = []
    for block in lines:
        for logical in block.split("\n"):
            wrapped.extend(_wrap_line_word_cached(logical, limit))
    return wrapped


def copy_to_clipboard(
    text: str,
    out: TextIO,
    *,
    use_system_clipboard: bool = True,
) -> None:
    """Copy text to terminal (OSC 52) and system clipboard when available."""
    if not text:
        return

    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    with contextlib.suppress(OSError, ValueError):
        out.write(f"\033]52;c;{b64}\007")
        out.flush()

    if not use_system_clipboard:
        return

    cmd: list[str] | None = None
    if sys.platform == "darwin" and shutil.which("pbcopy"):
        cmd = ["pbcopy"]
    elif os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        cmd = ["wl-copy"]
    elif shutil.which("xclip"):
        cmd = ["xclip", "-selection", "clipboard"]
    elif shutil.which("xsel"):
        cmd = ["xsel", "--clipboard", "--input"]

    if cmd is not None:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=1.0,
            )


_CLIPBOARD_IMAGE_TYPES = ("image/png", "image/jpeg", "image/bmp", "image/gif")


def _run_clipboard_tool(cmd: list[str]) -> bytes | None:
    try:
        done = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _read_copied_file(uri_list: bytes) -> bytes | None:
    """The bytes of the first file in a text/uri-list clipboard entry."""
    for line in uri_list.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("file://"):
            continue
        path = urllib.parse.unquote(urllib.parse.urlparse(line.strip()).path)
        try:
            # One byte over the limit is enough for the caller to see that
            # the file is too large, without reading all of a huge one.
            with open(path, "rb") as fh:
                return fh.read(MAX_IMAGE_BYTES + 1)
        except OSError:
            return None
    return None


def _read_macos_clipboard_image() -> bytes | None:
    # osascript prints the PNG as «data PNGf89504E47...»
    out = _run_clipboard_tool(["osascript", "-e", "the clipboard as «class PNGf»"])
    match = re.search(rb"PNGf([0-9A-Fa-f]+)", out or b"")
    if match is None:
        return None
    try:
        return bytes.fromhex(match.group(1).decode("ascii"))
    except ValueError:
        return None


def read_clipboard_image() -> bytes | None:
    """The image on the system clipboard as file bytes, or None without one.

    A copied picture is read directly; a file copied in a file manager is
    read from disk. The caller checks that the bytes are a usable image.
    """
    if sys.platform == "darwin":
        return _read_macos_clipboard_image()
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
        list_cmd = ["wl-paste", "--list-types"]
        read_cmd = ["wl-paste", "--type"]
    elif shutil.which("xclip"):
        list_cmd = ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"]
        read_cmd = ["xclip", "-selection", "clipboard", "-o", "-t"]
    else:
        return None

    listed = _run_clipboard_tool(list_cmd)
    types = (listed or b"").decode("utf-8", errors="replace").split()
    for mime in _CLIPBOARD_IMAGE_TYPES:
        if mime in types:
            return _run_clipboard_tool([*read_cmd, mime])
    if "text/uri-list" in types:
        uri_list = _run_clipboard_tool([*read_cmd, "text/uri-list"])
        return _read_copied_file(uri_list) if uri_list else None
    return None
