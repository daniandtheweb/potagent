"""Shell command tool."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from potagent.tools.common import positive_int_arg
from potagent.tools.spec import ToolExecutionResult, ToolSpec

# The same tail as pi
MAX_LINES = 2_000
MAX_BYTES = 50 * 1024
POLL_SECONDS = 0.05
LIVE_SECONDS = 0.1
CHUNK_BYTES = 1024 * 1024
# Nothing should wait for a pager or an editor that nobody can use
QUIET_ENV = {"PAGER": "cat", "GIT_PAGER": "cat", "GIT_EDITOR": "true"}


def _start(root: Path, command: str, log: Any) -> subprocess.Popen[bytes]:
    """Start the command in bash, or the system shell without bash, writing to log."""
    bash = shutil.which("bash")
    return subprocess.Popen(
        [bash, "-c", command] if bash else command,
        shell=bash is None,
        cwd=root,
        env={**os.environ, **QUIET_ENV},
        stdin=subprocess.DEVNULL,
        # One stream keeps stdout and stderr in the order they were printed
        stdout=log,
        stderr=subprocess.STDOUT,
        # Its own process group, so a kill reaches everything it started
        start_new_session=os.name == "posix",
    )


def _kill(proc: subprocess.Popen[bytes]) -> None:
    """Stop the command and everything it started: politely, then for sure."""
    if os.name != "posix":
        with contextlib.suppress(OSError):
            proc.kill()
        return
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=0.2)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _count_lines(path: Path) -> int:
    """The number of lines in the file; a last line without "\n" counts too."""
    count = 0
    last = b"\n"
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_BYTES):
            count += chunk.count(b"\n")
            last = chunk[-1:]
    return count + (last != b"\n")


def _tail(path: Path) -> tuple[list[str], bool]:
    """The file's last lines, up to MAX_LINES and MAX_BYTES, and whether a line was cut.

    The first line kept is a whole one unless the last line alone is over
    MAX_BYTES; then only its last MAX_BYTES are kept, and the bool is True.
    """
    with path.open("rb") as fh:
        size = fh.seek(0, os.SEEK_END)
        # One byte more for the final newline, which isn't shown
        start = max(0, size - MAX_BYTES - 1)
        fh.seek(start)
        data = fh.read().removesuffix(b"\n")
    line_cut = False
    if start > 0:
        newline = data.find(b"\n")
        if newline == -1:
            line_cut = True
            data = data[-MAX_BYTES:]
        else:
            data = data[newline + 1 :]
    if not data and not line_cut:
        return [], False
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return text.split("\n")[-MAX_LINES:], line_cut


def _wait(
    proc: subprocess.Popen[bytes],
    log_path: Path,
    timeout: int | None,
    is_cancelled: Callable[[], bool] | None,
    on_output: Callable[[str], None] | None,
) -> str | None:
    """Wait for the shell to exit; "timeout" or "cancelled" when it was stopped.

    Only the shell is waited for: a background process it started may keep
    writing to the log, but it doesn't hold the call.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    shown_size = 0
    shown_at = 0.0
    while proc.poll() is None:
        if is_cancelled is not None and is_cancelled():
            _kill(proc)
            return "cancelled"
        if deadline is not None and time.monotonic() >= deadline:
            _kill(proc)
            return "timeout"
        if on_output is not None and time.monotonic() - shown_at >= LIVE_SECONDS:
            size = log_path.stat().st_size
            if size != shown_size:
                shown_size, shown_at = size, time.monotonic()
                with contextlib.suppress(Exception):
                    on_output("\n".join(_tail(log_path)[0]))
        time.sleep(POLL_SECONDS)
    return None


def _status(
    proc: subprocess.Popen[bytes], stopped: str | None, timeout: int | None
) -> str:
    """How the command ended, for the status line."""
    if stopped == "cancelled":
        return "Cancelled by user"
    if stopped == "timeout":
        return f"Timed out after {timeout} second{'' if timeout == 1 else 's'}"
    if proc.returncode < 0:
        return f"Killed by signal {-proc.returncode}"
    return f"Exit code {proc.returncode}"


def _run_shell(
    root: Path,
    args: dict[str, Any],
    *,
    is_cancelled: Callable[[], bool] | None = None,
    on_output: Callable[[str], None] | None = None,
) -> ToolExecutionResult:
    command = str(args["command"])
    timeout = positive_int_arg(args, "timeout")

    # The full output is kept, so a cut-off result never means running again
    with tempfile.NamedTemporaryFile(
        prefix="potagent-shell-", suffix=".log", delete=False
    ) as log:
        log_path = Path(log.name)
        proc = _start(root, command, log)
    try:
        stopped = _wait(proc, log_path, timeout, is_cancelled, on_output)
    except BaseException:
        # Ctrl+C in one-shot mode: the command is in its own process group,
        # so it never got the SIGINT and must be stopped here
        _kill(proc)
        raise

    lines, line_cut = _tail(log_path)
    status = [_status(proc, stopped, timeout)]
    total = _count_lines(log_path)
    if line_cut:
        status.append(f"Showing the last {MAX_BYTES // 1024} KB of line {total}")
    elif len(lines) < total:
        status.append(f"Showing lines {total - len(lines) + 1}-{total} of {total}")
    status.append(f"Full output: {log_path}")

    output = "\n".join(lines) if lines else "(no output)"
    return ToolExecutionResult(
        # No period after the path, so it can't be copied as part of it
        f"{output}\n[{'. '.join(status)}]",
        is_error=stopped is not None or proc.returncode != 0,
    )


def make_run_shell_tool(root: Path) -> ToolSpec:
    """Create the run_shell tool specification."""
    return ToolSpec(
        name="run_shell",
        description=(
            "Run a command in bash in the workspace folder. stdout and stderr are "
            f"combined; the last {MAX_LINES} lines or {MAX_BYTES // 1024} KB are "
            "shown, and the full output is saved to the file named at the end. "
            "There is no timeout unless one is given. stdin is closed, so "
            "commands that ask for input fail instead of waiting."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Command to run.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Seconds to let it run before stopping it.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        handler=lambda args, **kw: _run_shell(root, args, **kw),
        guidelines=("Prefer read_file, glob, and grep for file inspection.",),
        risk="exec",
        supports_cancel=True,
        supports_output_stream=True,
    )
