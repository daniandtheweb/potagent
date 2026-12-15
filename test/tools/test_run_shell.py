"""Tests for the run_shell tool."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from potagent.tools.registry import build_default_registry
from potagent.tools.shell.run_shell import _run_shell
from potagent.tools.spec import ToolExecutionResult

PY = json.dumps(sys.executable)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Keep the full-output files out of the real temp folder
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(logs))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return workspace


def run(ws: Path, command: str, **args: object) -> ToolExecutionResult:
    registry = build_default_registry(ws, enable_web=False)
    return registry.execute("run_shell", json.dumps({"command": command, **args}))


def python(script: str) -> str:
    return f"{PY} -c {json.dumps(script)}"


def split(result: ToolExecutionResult) -> tuple[list[str], str, Path]:
    """The output lines, the status line, and the full-output file."""
    *lines, status = result.output.split("\n")
    log = Path(status.split("Full output: ")[1].removesuffix("]"))
    return lines, status, log


def test_runs_in_the_workspace(ws: Path) -> None:
    (ws / "hello.txt").write_text("hi\n")
    result = run(ws, "pwd && cat hello.txt")
    lines, status, log = split(result)
    assert not result.is_error
    assert lines == [str(ws.resolve()), "hi"]
    assert status == f"[Exit code 0. Full output: {log}]"
    assert log.read_text() == f"{ws.resolve()}\nhi\n"


def test_failure_is_an_error_with_its_exit_code(ws: Path) -> None:
    result = run(ws, "echo oops; exit 3")
    assert result.is_error
    assert split(result)[1].startswith("[Exit code 3. Full output: ")


def test_stdout_and_stderr_keep_their_order(ws: Path) -> None:
    result = run(ws, "echo a; echo b >&2; echo c; echo d >&2")
    assert split(result)[0] == ["a", "b", "c", "d"]


def test_no_output(ws: Path) -> None:
    assert split(run(ws, "true"))[0] == ["(no output)"]


def test_the_tail_is_kept(ws: Path) -> None:
    result = run(ws, python("[print(f'row {i}') for i in range(3000)]; print('END')"))
    lines, status, log = split(result)
    # Line 1002 is "row 1001"
    assert lines[0] == "row 1001"
    assert lines[-1] == "END"
    assert len(lines) == 2000
    assert status.startswith("[Exit code 0. Showing lines 1002-3001 of 3001. Full")
    assert log.read_text().startswith("row 0\n")


def test_the_tail_is_kept_after_megabytes(ws: Path) -> None:
    # The old tool dropped everything after its first 512 KB
    result = run(ws, python("[print('x' * 100) for _ in range(20000)]; print('FINAL')"))
    lines, status, _ = split(result)
    assert lines[-1] == "FINAL"
    assert sum(len(line) + 1 for line in lines) <= 50 * 1024
    assert "of 20001." in status


def test_a_huge_last_line(ws: Path) -> None:
    result = run(ws, python("print('y' * 100_000)"))
    lines, status, _ = split(result)
    assert lines == ["y" * 50 * 1024]
    assert "Showing the last 50 KB of line 1." in status


def test_background_children_do_not_hold_the_call(ws: Path) -> None:
    started = time.monotonic()
    result = run(ws, "(sleep 5 &); echo started")
    assert time.monotonic() - started < 2
    assert split(result)[0] == ["started"]


def test_timeout(ws: Path) -> None:
    result = run(ws, "echo BEFORE; sleep 5", timeout=1)
    lines, status, _ = split(result)
    assert result.is_error
    assert lines == ["BEFORE"]
    assert status.startswith("[Timed out after 1 second. Full output: ")
    assert run(ws, "true", timeout="soon").output == (
        "Error: timeout must be a positive integer, got 'soon'"
    )


def test_cancel_is_quick(ws: Path) -> None:
    registry = build_default_registry(ws, enable_web=False)
    started = time.monotonic()
    threading.Timer(0.2, lambda: cancelled.append(True)).start()
    cancelled: list[bool] = []
    result = registry.execute(
        "run_shell",
        json.dumps({"command": "echo STARTED; sleep 20"}),
        is_cancelled=lambda: bool(cancelled),
    )
    assert time.monotonic() - started < 2
    assert result.is_error
    lines, status, _ = split(result)
    assert lines == ["STARTED"]
    assert status.startswith("[Cancelled by user. Full output: ")


def test_ctrl_c_kills_the_command(ws: Path) -> None:
    started = time.monotonic()

    def interrupt() -> bool:
        if time.monotonic() - started > 0.2:
            raise KeyboardInterrupt
        return False

    with pytest.raises(KeyboardInterrupt):
        _run_shell(
            ws.resolve(),
            {"command": "sleep 1; touch marker"},
            is_cancelled=interrupt,
        )
    time.sleep(1.5)
    assert not (ws / "marker").exists()


def test_live_output(ws: Path) -> None:
    registry = build_default_registry(ws, enable_web=False)
    seen: list[str] = []
    script = "import time; print('first', flush=True); time.sleep(0.4); print('second')"
    result = registry.execute(
        "run_shell", json.dumps({"command": python(script)}), on_output=seen.append
    )
    assert split(result)[0] == ["first", "second"]
    assert "first" in seen


def test_stdin_is_not_inherited(ws: Path) -> None:
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"stolen-keystrokes\n")
    os.close(write_fd)
    saved_stdin = os.dup(0)
    try:
        os.dup2(read_fd, 0)
        result = run(ws, "cat")
    finally:
        os.dup2(saved_stdin, 0)
        os.close(saved_stdin)
        os.close(read_fd)
    assert split(result)[0] == ["(no output)"]


def test_environment_and_shell(ws: Path) -> None:
    lines = split(run(ws, "echo $PAGER $GIT_PAGER $GIT_EDITOR"))[0]
    assert lines == ["cat cat true"]
    if shutil.which("bash"):
        assert split(run(ws, "[[ -n $BASH_VERSION ]] && echo bash"))[0] == ["bash"]
