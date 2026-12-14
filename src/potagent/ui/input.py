"""Raw TTY mode management, escape/mouse decoding, and key reading."""

from __future__ import annotations

import contextlib
import os
import select
from collections.abc import Iterator
from typing import TextIO

try:
    import termios
except ImportError:  # pragma: no cover - non-POSIX (e.g. Windows)
    termios = None  # type: ignore[assignment]


class TerminalError(RuntimeError):
    """Raised when the interactive TUI cannot initialize a raw TTY."""


_CTRL_BYTE_MAP: dict[int, str] = {
    0x0D: "enter",
    0x0A: "newline",
    0x7F: "backspace",
    0x08: "backspace",
    0x03: "ctrl+c",
    0x04: "ctrl+d",
    0x01: "home",
    0x05: "end",
    0x15: "ctrl+u",
    0x17: "ctrl+w",
    0x16: "ctrl+v",
    0x0C: "ctrl+l",
    0x09: "tab",
}

_CSI_KEY_MAP: dict[str, str] = {
    "A": "up",
    "B": "down",
    "C": "right",
    "D": "left",
    "H": "home",
    "F": "end",
    "1~": "home",
    "4~": "end",
    "5~": "page_up",
    "6~": "page_down",
    "7~": "home",
    "8~": "end",
    "3~": "delete",
    "1;5F": "ctrl+end",
    "13;2u": "newline",
    "13;5u": "newline",
    "118;5u": "ctrl+v",
}

_SS3_MAP: dict[str, str] = {
    "A": "up",
    "B": "down",
    "C": "right",
    "D": "left",
    "H": "home",
    "F": "end",
}


def parse_sgr_mouse(seq: str) -> tuple[str, int, int, bool] | None:
    """Parse an SGR mouse sequence '<btn;col;rowM/m' into (action, r0, c0, alt)."""
    if not seq.startswith("<") or len(seq) < 6:
        return None
    final = seq[-1]
    if final not in ("M", "m"):
        return None
    parts = seq[1:-1].split(";")
    if len(parts) != 3:
        return None
    try:
        btn = int(parts[0])
        col1 = int(parts[1])
        row1 = int(parts[2])
    except ValueError:
        return None

    row0 = max(0, row1 - 1)
    col0 = max(0, col1 - 1)
    alt_held = bool(btn & 8)

    if btn & 64:
        wheel = btn & 3
        if wheel == 0:
            return ("wheel_up", row0, col0, alt_held)
        if wheel == 1:
            return ("wheel_down", row0, col0, alt_held)
        return None

    if (btn & 3) != 0:
        return None
    if (btn & 32) and final == "M":
        return ("drag", row0, col0, alt_held)
    if not (btn & 32) and final == "M":
        return ("press", row0, col0, alt_held)
    if final == "m":
        return ("release", row0, col0, alt_held)
    return None


@contextlib.contextmanager
def _raw_input_mode(fd: int, out: TextIO) -> Iterator[None]:
    """Enter alternate screen, raw input, bracketed paste, and SGR mouse mode."""
    if termios is None:
        raise TerminalError(
            "Interactive TUI requires a POSIX terminal (Linux/macOS or WSL). "
            "Use -p/--prompt for non-interactive mode."
        )
    try:
        old = termios.tcgetattr(fd)
        new = termios.tcgetattr(fd)
        new[0] &= ~(termios.IXON | termios.ICRNL)
        new[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG | termios.IEXTEN)
        new[6][termios.VMIN] = 1
        new[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSADRAIN, new)
    except (termios.error, OSError) as exc:
        raise TerminalError(
            "Interactive TUI requires a TTY. Use -p/--prompt for non-interactive mode."
        ) from exc
    out.write("\033[?1049h\033[2J\033[H\033[?2004h\033[?1000h\033[?1002h\033[?1006h")
    out.flush()
    try:
        yield
    finally:
        out.write("\033[?1006l\033[?1002l\033[?1000l\033[?2004l\033[?25h\033[?1049l")
        out.flush()
        with contextlib.suppress(termios.error, OSError):
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if not ready:
            break
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _read_bracketed_paste(fd: int) -> tuple[str, str]:
    pasted = bytearray()
    end_marker = b"\x1b[201~"
    while True:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if not ready:
            break
        chunk = os.read(fd, 1)
        if not chunk:
            break
        pasted.extend(chunk)
        if pasted.endswith(end_marker):
            del pasted[-len(end_marker) :]
            break
    text = pasted.decode("utf-8", errors="replace")
    return ("paste", text.replace("\r\n", "\n").replace("\r", "\n"))


def _read_csi_sequence(fd: int) -> tuple[str, str]:
    params = bytearray()
    for _ in range(32):
        ready, _, _ = select.select([fd], [], [], 0.03)
        if not ready:
            return ("noop", "")
        ch = os.read(fd, 1)
        if not ch:
            return ("noop", "")
        if 0x40 <= ch[0] <= 0x7E:
            seq = params.decode("ascii", errors="ignore") + ch.decode("ascii")
            break
        params.extend(ch)
    else:
        return ("noop", "")

    if seq == "[":
        # Linux console function keys: ESC [ [ A..E carry one more byte.
        _read_exact(fd, 1)
        return ("noop", "")

    if seq.startswith("<") and seq[-1] in ("M", "m"):
        return ("mouse", seq)
    if seq == "200~":
        return _read_bracketed_paste(fd)
    return (_CSI_KEY_MAP.get(seq, "noop"), "")


def _read_escape_sequence(fd: int) -> tuple[str, str]:
    ready, _, _ = select.select([fd], [], [], 0.03)
    if not ready:
        return ("esc", "")
    nxt = os.read(fd, 1)
    if not nxt:
        return ("esc", "")
    if nxt == b"[":
        return _read_csi_sequence(fd)
    if nxt == b"O":
        ready2, _, _ = select.select([fd], [], [], 0.03)
        if not ready2:
            return ("noop", "")
        code = os.read(fd, 1).decode("ascii", errors="ignore")
        return (_SS3_MAP.get(code, "noop"), "")
    if nxt in (b"\r", b"\n"):
        return ("newline", "")
    if nxt == b"\x1b":
        # Alt/Meta + a key that itself sends an escape sequence (ESC ESC [ A),
        # or Esc pressed right before one: decode the inner sequence.
        return _read_escape_sequence(fd)
    if nxt[0] >= 0xC0:
        # Alt + a non-ASCII character: swallow its UTF-8 continuation bytes.
        _read_utf8_char(fd, nxt)
    return ("noop", "")


def _read_utf8_char(fd: int, first: bytes) -> tuple[str, str]:
    b0 = first[0]
    extra_needed = 0
    if 0xC0 <= b0 <= 0xDF:
        extra_needed = 1
    elif 0xE0 <= b0 <= 0xEF:
        extra_needed = 2
    elif 0xF0 <= b0 <= 0xF7:
        extra_needed = 3

    raw = first + (_read_exact(fd, extra_needed) if extra_needed else b"")
    ch = raw.decode("utf-8", errors="replace")
    if len(ch) == 1 and ord(ch) < 32:
        return ("noop", "")
    return ("char", ch)


def read_key(
    fd: int,
    resize_flag: list[bool] | None = None,
    wake_flag: list[bool] | None = None,
) -> tuple[str, str]:
    """Read a single key or mouse event from a raw TTY file descriptor."""
    while True:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if resize_flag is not None and resize_flag[0]:
            resize_flag[0] = False
            return ("resize", "")
        # Input goes first: a wake asked again on every tick (the scrolling
        # of a dragged selection) would otherwise keep it from being read
        if ready:
            break
        if wake_flag is not None and wake_flag[0]:
            wake_flag[0] = False
            return ("tick", "")

    first = os.read(fd, 1)
    if not first:
        return ("eof", "")

    b0 = first[0]
    if (mapped := _CTRL_BYTE_MAP.get(b0)) is not None:
        return (mapped, "")
    if b0 == 0x1B:
        return _read_escape_sequence(fd)
    return _read_utf8_char(fd, first)


def _mouse_drag_alt(event: tuple[str, str]) -> bool | None:
    parsed = parse_sgr_mouse(event[1]) if event[0] == "mouse" else None
    return parsed[3] if parsed is not None and parsed[0] == "drag" else None


class TTYKeyReader:
    """Buffered raw TTY reader that coalesces queued mouse drag events."""

    def __init__(
        self,
        fd: int,
        resize_flag: list[bool] | None = None,
        wake_flag: list[bool] | None = None,
    ) -> None:
        self.fd = fd
        self._resize_flag = resize_flag
        self._wake_flag = wake_flag
        self._pending: tuple[str, str] | None = None

    def has_pending(self) -> bool:
        """Return whether a buffered lookahead event is waiting."""
        return self._pending is not None

    def _poll_raw(self, *, check_wake: bool) -> tuple[str, str] | None:
        if self._resize_flag is not None and self._resize_flag[0]:
            self._resize_flag[0] = False
            return ("resize", "")
        ready, _, _ = select.select([self.fd], [], [], 0.0)
        if ready:
            return read_key(self.fd, self._resize_flag, None)
        if check_wake and self._wake_flag is not None and self._wake_flag[0]:
            self._wake_flag[0] = False
            return ("tick", "")
        return None

    def _coalesce_drag(
        self, event: tuple[str, str], *, check_wake: bool
    ) -> tuple[str, str]:
        drag_alt = _mouse_drag_alt(event)
        if drag_alt is None:
            return event
        latest = event
        while (nxt := self._poll_raw(check_wake=check_wake)) is not None:
            if _mouse_drag_alt(nxt) == drag_alt:
                latest = nxt
                continue
            self._pending = nxt
            break
        return latest

    def read_next(self) -> tuple[str, str]:
        """Block until the next event, coalescing any queued mouse drag burst."""
        ev = (
            self._pending
            if self._pending is not None
            else read_key(self.fd, self._resize_flag, self._wake_flag)
        )
        self._pending = None
        return self._coalesce_drag(ev, check_wake=True)

    def poll_next(self, *, check_wake: bool = True) -> tuple[str, str] | None:
        """Return the next ready event without blocking, or None if idle."""
        ev = self._pending
        self._pending = None
        if ev is None:
            ev = self._poll_raw(check_wake=check_wake)
        if ev is None:
            return None
        return self._coalesce_drag(ev, check_wake=check_wake)
