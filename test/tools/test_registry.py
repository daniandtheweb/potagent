"""Tests for ToolRegistry, build_default_registry, and argument/error checks."""

from __future__ import annotations

import json
from pathlib import Path

from potagent.tools.registry import ToolRegistry, build_default_registry
from potagent.tools.spec import TodoItem, ToolSpec


def test_default_registry_tools_and_schemas(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)
    names = [t.name for t in reg.list_tools()]
    assert names == [
        "list_dir",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "grep",
        "todo_write",
        "run_shell",
        "web_search",
        "web_fetch",
    ]
    schemas = reg.schemas()
    assert len(schemas) == 10
    for schema in schemas:
        assert schema["function"]["parameters"]["additionalProperties"] is False

    reg_no_web = build_default_registry(tmp_path, enable_web=False)
    assert len(reg_no_web.list_tools()) == 8


def test_tool_risk_classification_and_read_only_registry(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)
    risk_by_name = {spec.name: spec.risk for spec in reg.list_tools()}
    assert risk_by_name == {
        "list_dir": "read",
        "read_file": "read",
        "write_file": "write",
        "edit_file": "write",
        "glob": "read",
        "grep": "read",
        "todo_write": "read",
        "run_shell": "exec",
        "web_search": "read",
        "web_fetch": "read",
    }

    ro_reg = build_default_registry(tmp_path, read_only=True)
    ro_names = [spec.name for spec in ro_reg.list_tools()]
    assert ro_names == [
        "list_dir",
        "read_file",
        "glob",
        "grep",
        "todo_write",
        "web_search",
        "web_fetch",
    ]
    assert [s["function"]["name"] for s in ro_reg.schemas()] == ro_names

    ro_no_web = build_default_registry(tmp_path, enable_web=False, read_only=True)
    assert [spec.name for spec in ro_no_web.list_tools()] == [
        "list_dir",
        "read_file",
        "glob",
        "grep",
        "todo_write",
    ]

    for blocked, args in (
        ("write_file", '{"path": "a.txt", "content": "hi"}'),
        ("edit_file", '{"path": "a.txt", "old_string": "a", "new_string": "b"}'),
        ("run_shell", '{"command": "echo hi"}'),
    ):
        res = ro_reg.execute(blocked, args)
        assert res.is_error
        assert "disabled in read-only mode" in res.output

    (tmp_path / "note.txt").write_text("hello\n", encoding="utf-8")
    read_res = ro_reg.execute("read_file", '{"path": "note.txt"}')
    assert not read_res.is_error
    assert "hello" in read_res.output

    todo_res = ro_reg.execute(
        "todo_write",
        '{"todos": [{"content": "Inspect", "status": "in_progress"}]}',
    )
    assert not todo_res.is_error

    ro_reg.read_only = False
    assert len(ro_reg.list_tools()) == 10
    assert ro_reg.todos == [TodoItem(content="Inspect", status="in_progress")]


def test_registry_execute_validation_and_todos() -> None:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="ok_tool",
            description="Echo args",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: f"got:{args}",
        )
    )
    reg.register(
        ToolSpec(
            name="boom_tool",
            description="Raises",
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: (_ for _ in ()).throw(RuntimeError("kaboom")),
        )
    )

    unknown = reg.execute("missing", "{}")
    assert unknown.is_error
    assert "unknown tool 'missing'" in unknown.output

    bad_json = reg.execute("ok_tool", "{broken")
    assert bad_json.is_error
    assert "invalid JSON arguments" in bad_json.output

    non_obj = reg.execute("ok_tool", "[1, 2]")
    assert non_obj.is_error
    assert "must be a JSON object" in non_obj.output

    empty_args = reg.execute("ok_tool", "   ")
    assert not empty_args.is_error
    assert empty_args.output == "got:{}"

    boom = reg.execute("boom_tool", "{}")
    assert boom.is_error
    assert "kaboom" in boom.output

    reg.set_todos([TodoItem(content="Task 1", status="in_progress")])
    assert reg.todos == [TodoItem(content="Task 1", status="in_progress")]
    reg.clear_todos()
    assert reg.todos == []


def test_execute_stops_waiting_on_cancel_for_non_cancellable_tool() -> None:
    import threading
    import time

    release = threading.Event()
    finished = threading.Event()

    def _slow(_args: dict[str, object]) -> str:
        release.wait(timeout=10.0)
        finished.set()
        return "late result"

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="slow",
            description="blocks until released",
            parameters={"type": "object", "properties": {}},
            handler=_slow,
        )
    )
    reg.register(
        ToolSpec(
            name="boom",
            description="raises",
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: 1 / 0,  # type: ignore[arg-type,return-value]
        )
    )

    started = time.monotonic()
    res = reg.execute(
        "slow", "{}", is_cancelled=lambda: time.monotonic() - started > 0.1
    )
    assert time.monotonic() - started < 2.0
    assert res.is_error
    assert res.output == "[cancelled by user]"
    assert not finished.is_set()
    release.set()
    assert finished.wait(timeout=5.0)

    # Without a cancel request the result and errors come back as usual.
    release.set()
    ok = reg.execute("slow", "{}", is_cancelled=lambda: False)
    assert (ok.output, ok.is_error) == ("late result", False)
    err = reg.execute("boom", "{}", is_cancelled=lambda: False)
    assert err.is_error and "division by zero" in err.output


def test_arguments_are_checked_before_the_tool_runs(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path, enable_web=False)
    (tmp_path / "a.txt").write_text("x\nx\n")

    misnamed = reg.execute("read_file", '{"file_path": "a.txt"}')
    assert misnamed.is_error
    assert misnamed.output == (
        "Error: Invalid arguments for read_file:\n"
        "- path: missing\n"
        "Unknown arguments: file_path\n"
        "Parameters: path (string, required), offset (integer), limit (integer)"
    )

    # "false" as a string is false, not a true non-empty string
    edit = reg.execute(
        "edit_file",
        '{"path": "a.txt", "old_string": "x", "new_string": "y", '
        '"replace_all": "false"}',
    )
    assert edit.is_error
    assert "matches 2 times" in edit.output
    assert (tmp_path / "a.txt").read_text() == "x\nx\n"

    shell = reg.execute("run_shell", '{"command": ["echo", "hi"]}')
    assert "- command: expected a string, got ['echo', 'hi']" in shell.output


def test_double_encoded_arguments_are_parsed(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path, enable_web=False)
    (tmp_path / "a.txt").write_text("hello\n")
    result = reg.execute("read_file", json.dumps(json.dumps({"path": "a.txt"})))
    assert result.output == "1: hello"


def test_unknown_tools_get_the_likeliest_meant_one(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path, enable_web=False)
    tools = (
        "Tools: list_dir, read_file, write_file, edit_file, glob, grep, todo_write, "
        "run_shell"
    )
    assert reg.execute("readfile", "{}").output == (
        f"Error: unknown tool 'readfile'. Did you mean read_file? {tools}"
    )
    assert reg.execute("bash", "{}").output == f"Error: unknown tool 'bash'. {tools}"


def test_prepare_fixes_arguments_before_the_check() -> None:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="echo",
            description="Echo text",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            prepare=lambda args: {"text": args.get("text", args.get("message"))},
            handler=lambda args: args["text"],
        )
    )
    assert reg.execute("echo", '{"message": "hi"}').output == "hi"
