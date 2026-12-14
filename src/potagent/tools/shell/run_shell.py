"""Interruptible workspace shell execution tool."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from potagent.tools.common import (
    SHELL_MAX_BYTES,
    SHELL_MAX_LINES,
    SHELL_STREAM_CAP_BYTES,
    truncate_tail,
)
from potagent.tools.spec import ToolSpec


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        for _ in range(10):
            if proc.poll() is not None:
                return
            time.sleep(0.02)
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        with contextlib.suppress(OSError):
            proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=1.0)


def _format_shell_streams(
    out_bytes: bytes,
    out_ovf: int,
    err_bytes: bytes,
    err_ovf: int,
) -> list[str]:
    parts: list[str] = []
    for label, raw_bytes, ovf in (
        ("stdout", out_bytes, out_ovf),
        ("stderr", err_bytes, err_ovf),
    ):
        if not raw_bytes:
            continue
        raw_txt = raw_bytes.decode("utf-8", errors="replace")
        tail_txt, tail_trunc, omitted_lines = truncate_tail(
            raw_txt,
            max_lines=SHELL_MAX_LINES,
            max_bytes=SHELL_MAX_BYTES,
        )
        notes: list[str] = []
        if tail_trunc:
            notes.append(f"omitted {omitted_lines:,} earlier lines")
        if ovf > 0:
            notes.append(f"stream capped ({ovf:,} bytes dropped)")
        if notes:
            parts.append(
                f"{label}:\n... [tail truncated: {', '.join(notes)}]\n{tail_txt}"
            )
        elif tail_txt:
            parts.append(f"{label}:\n{tail_txt}")
    return parts


class _ShellRunner:
    """Stateful runner for draining, cancelling, and tail-formatting a command."""

    def __init__(
        self,
        root: Path,
        command: str,
        timeout: int,
        *,
        is_cancelled: Callable[[], bool] | None = None,
        on_output: Callable[[str], None] | None = None,
    ) -> None:
        self.root = root
        self.command = command
        self.timeout = timeout
        self.is_cancelled = is_cancelled
        self.on_output = on_output

        self._buf_lock = threading.Lock()
        self._out_buf = bytearray()
        self._err_buf = bytearray()
        self._out_overflow = [0]
        self._err_overflow = [0]
        self._last_sizes = (0, 0)
        self._last_emit = 0.0

    def _start(self) -> subprocess.Popen[bytes]:
        popen_kwargs: dict[str, Any] = {
            "shell": True,
            "cwd": self.root,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        return subprocess.Popen(self.command, **popen_kwargs)

    def _drain(self, pipe: Any, buf: bytearray, overflow: list[int]) -> None:
        if pipe is None:
            return
        cap = SHELL_STREAM_CAP_BYTES
        try:
            read_fn = getattr(pipe, "read1", pipe.read)
            while chunk := read_fn(8192):
                with self._buf_lock:
                    space = max(0, cap - len(buf))
                    if space:
                        buf.extend(chunk[:space])
                    if len(chunk) > space:
                        overflow[0] += len(chunk) - space
        except OSError:
            pass

    def _maybe_emit_live(self, *, force: bool = False) -> None:
        if self.on_output is None:
            return
        now_mono = time.monotonic()
        with self._buf_lock:
            cur_sizes = (len(self._out_buf), len(self._err_buf))
            if cur_sizes == (0, 0) or cur_sizes == self._last_sizes:
                return
            if not force and (now_mono - self._last_emit) < 0.08:
                return
            out_snap = bytes(self._out_buf)
            err_snap = bytes(self._err_buf)
            out_ovf = self._out_overflow[0]
            err_ovf = self._err_overflow[0]
            self._last_sizes = cur_sizes
            self._last_emit = now_mono
        stream_secs = _format_shell_streams(out_snap, out_ovf, err_snap, err_ovf)
        if stream_secs:
            with contextlib.suppress(Exception):
                self.on_output("\n".join(stream_secs))

    def _wait_for_exit(self, proc: subprocess.Popen[bytes]) -> str:
        deadline = time.monotonic() + self.timeout
        while True:
            rc = proc.poll()
            if rc is not None:
                return str(rc)
            self._maybe_emit_live()
            if self.is_cancelled is not None and self.is_cancelled():
                _kill_process_group(proc)
                return "cancelled"
            if time.monotonic() >= deadline:
                _kill_process_group(proc)
                return "timeout"
            time.sleep(0.05)

    def _build_result(self, state_status: str) -> str:
        sections = [f"exit_code: {state_status}"]
        if state_status == "cancelled":
            sections.append("[command cancelled by user]")
        elif state_status == "timeout":
            sections.append(f"[timed out after {self.timeout}s]")

        with self._buf_lock:
            out_final = bytes(self._out_buf)
            err_final = bytes(self._err_buf)
            out_ovf_final = self._out_overflow[0]
            err_ovf_final = self._err_overflow[0]

        sections.extend(
            _format_shell_streams(out_final, out_ovf_final, err_final, err_ovf_final)
        )
        return "\n".join(sections)

    def run(self) -> str:
        proc = self._start()
        t_out = threading.Thread(
            target=self._drain,
            args=(proc.stdout, self._out_buf, self._out_overflow),
            daemon=True,
        )
        t_err = threading.Thread(
            target=self._drain,
            args=(proc.stderr, self._err_buf, self._err_overflow),
            daemon=True,
        )
        try:
            t_out.start()
            t_err.start()
            state_status = self._wait_for_exit(proc)
            join_wait = 0.5 if state_status in ("cancelled", "timeout") else 2.0
            t_out.join(timeout=join_wait)
            t_err.join(timeout=join_wait)
        except BaseException:
            # e.g. Ctrl-C in one-shot mode: the child runs in its own session
            # and never sees the SIGINT, so it must be killed explicitly.
            _kill_process_group(proc)
            raise
        finally:
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()

        return self._build_result(state_status)


def _run_shell(
    root: Path,
    args: dict[str, Any],
    *,
    is_cancelled: Callable[[], bool] | None = None,
    on_output: Callable[[str], None] | None = None,
) -> str:
    command = str(args["command"])
    timeout = min(max(1, int(args.get("timeout") or 30)), 120)
    return _ShellRunner(
        root,
        command,
        timeout,
        is_cancelled=is_cancelled,
        on_output=on_output,
    ).run()


def make_run_shell_tool(root: Path) -> ToolSpec:
    """Create the workspace-scoped run_shell tool specification."""
    return ToolSpec(
        name="run_shell",
        description=(
            "Execute a shell command in the workspace directory (interruptible "
            "and tail-truncated so errors stay visible)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (1-120, default 30).",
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
