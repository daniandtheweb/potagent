"""Running ripgrep for the search tools."""

from __future__ import annotations

import shutil
import subprocess
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

READ_BYTES = 64 * 1024
# How often a running search checks whether the user cancelled it
CANCEL_POLL_SECONDS = 0.05


def find_rg() -> str | None:
    """The path of the rg binary, or None when ripgrep isn't installed."""
    return shutil.which("rg")


def _kill_when_cancelled(
    proc: subprocess.Popen[bytes],
    is_cancelled: Callable[[], bool],
    done: threading.Event,
) -> None:
    """Kill rg once the user cancels; its output then ends and the reader stops."""
    while not done.wait(CANCEL_POLL_SECONDS):
        if is_cancelled():
            proc.kill()
            return


def stream_rg(
    rg: str,
    args: list[str],
    cwd: Path,
    *,
    separator: bytes = b"\n",
    is_cancelled: Callable[[], bool] | None = None,
) -> Iterator[str]:
    """Run rg in cwd and yield its output records as it prints them.

    Records are split on separator, such as b"\\0" with --null. Stopping the
    iteration early kills rg, so a search ends as soon as the caller has
    enough results, and so does a cancel.

    --no-config keeps the user's ripgrep config from changing the output, and
    --no-messages leaves out errors about unreadable files, which would
    otherwise fail a search that still found results. An error with no
    results, such as an invalid glob, is raised as a ValueError with rg's
    message.
    """
    command = [rg, "--no-config", "--no-messages", *args]
    proc = subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    done = threading.Event()
    if is_cancelled is not None:
        threading.Thread(
            target=_kill_when_cancelled,
            args=(proc, is_cancelled, done),
            daemon=True,
        ).start()

    found = False
    try:
        pending = b""
        while chunk := proc.stdout.read1(READ_BYTES):
            *records, pending = (pending + chunk).split(separator)
            for record in records:
                found = True
                yield record.decode("utf-8", errors="replace")
        if pending:
            found = True
            yield pending.decode("utf-8", errors="replace")
        proc.wait()
        error = proc.stderr.read().decode("utf-8", errors="replace").strip()
    finally:
        done.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()

    # Exit 1 only means nothing matched; a kill after a cancel is not an error
    cancelled = is_cancelled is not None and is_cancelled()
    if proc.returncode not in (0, 1) and not found and not cancelled:
        message = error.removeprefix("rg: ")
        raise ValueError(message or f"ripgrep failed (exit code {proc.returncode})")
