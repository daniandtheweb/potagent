"""Tests for the run_shell workspace tool."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from potagent.tools.common import SHELL_MAX_LINES
from potagent.tools.registry import build_default_registry


def test_run_shell_runs_in_workspace_and_streams_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("hi\n", encoding="utf-8")
    reg = build_default_registry(ws)

    sh_res = reg.execute("run_shell", '{"command": "pwd && cat hello.txt"}')
    assert not sh_res.is_error
    assert "exit_code: 0" in sh_res.output
    assert str(ws.resolve()) in sh_res.output
    assert "hi" in sh_res.output

    monkeypatch.setattr(
        "potagent.tools.shell.run_shell.SHELL_STREAM_CAP_BYTES",
        32,
    )
    py = json.dumps(sys.executable)
    script = "print('A' * 100)"
    cmd = f"{py} -c {json.dumps(script)}"
    cap_res = reg.execute("run_shell", json.dumps({"command": cmd}))
    assert not cap_res.is_error
    assert "stream capped" in cap_res.output
    assert "bytes dropped" in cap_res.output


def test_run_shell_tail_truncation_timeout_partial_and_cancel(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    reg = build_default_registry(ws)

    # Tail truncation preserves the final lines (END_MARKER).
    n_noise = SHELL_MAX_LINES + 50
    cmd_noise = (
        f'python3 -c \'for i in range({n_noise}): print(f"row_{{i}}"); '
        'print("END_MARKER")\''
    )
    noise_res = reg.execute("run_shell", json.dumps({"command": cmd_noise}))
    assert not noise_res.is_error
    assert "END_MARKER" in noise_res.output
    assert "tail truncated" in noise_res.output
    assert "row_0\n" not in noise_res.output

    # Timeout captures partial stdout.
    to_res = reg.execute(
        "run_shell",
        json.dumps({"command": "echo BEFORE_TIMEOUT; sleep 5", "timeout": 1}),
    )
    assert not to_res.is_error
    assert "exit_code: timeout" in to_res.output
    assert "BEFORE_TIMEOUT" in to_res.output

    # Live cancellation interrupts a sleeping shell command quickly.
    cancelled = False

    def _trigger() -> None:
        nonlocal cancelled
        time.sleep(0.15)
        cancelled = True

    threading.Thread(target=_trigger, daemon=True).start()
    t0 = time.monotonic()
    cancel_res = reg.execute(
        "run_shell",
        json.dumps({"command": "echo STARTED; sleep 20", "timeout": 30}),
        is_cancelled=lambda: cancelled,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.5
    assert "exit_code: cancelled" in cancel_res.output
    assert "command cancelled by user" in cancel_res.output


def test_run_shell_streams_live_output_via_on_output(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)
    seen: list[str] = []
    py = json.dumps(sys.executable)
    script = (
        "import time; "
        "print('first_chunk', flush=True); "
        "time.sleep(0.2); "
        "print('second_chunk', flush=True)"
    )
    cmd = f"{py} -c {json.dumps(script)}"
    res = reg.execute(
        "run_shell",
        json.dumps({"command": cmd}),
        on_output=seen.append,
    )
    assert not res.is_error
    assert "first_chunk" in res.output
    assert "second_chunk" in res.output
    assert any("first_chunk" in s and "second_chunk" not in s for s in seen)


def test_run_shell_does_not_inherit_stdin(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    reg = build_default_registry(ws)

    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"stolen-keystrokes\n")
    os.close(write_fd)
    saved_stdin = os.dup(0)
    try:
        os.dup2(read_fd, 0)
        res = reg.execute("run_shell", '{"command": "cat"}')
    finally:
        os.dup2(saved_stdin, 0)
        os.close(saved_stdin)
        os.close(read_fd)

    assert not res.is_error
    assert "exit_code: 0" in res.output
    assert "stolen-keystrokes" not in res.output


def test_run_shell_kills_command_when_interrupted(tmp_path: Path) -> None:
    from potagent.tools.shell.run_shell import _run_shell

    ws = tmp_path / "ws"
    ws.mkdir()
    marker = ws / "marker"
    started = time.monotonic()

    def _interrupt() -> bool:
        if time.monotonic() - started > 0.2:
            raise KeyboardInterrupt
        return False

    with pytest.raises(KeyboardInterrupt):
        _run_shell(
            ws.resolve(),
            {"command": "sleep 1; touch marker", "timeout": 10},
            is_cancelled=_interrupt,
        )

    time.sleep(1.5)
    assert not marker.exists()
