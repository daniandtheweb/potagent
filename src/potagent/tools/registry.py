"""Tool registry and default workspace tool assembly."""

from __future__ import annotations

import difflib
import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from potagent.tools.arguments import ArgumentError, check_arguments
from potagent.tools.files.edit_file import make_edit_file_tool
from potagent.tools.files.list_dir import make_list_dir_tool
from potagent.tools.files.read_file import make_read_file_tool
from potagent.tools.files.write_file import make_write_file_tool
from potagent.tools.search.glob_files import make_glob_tool
from potagent.tools.search.grep import make_grep_tool
from potagent.tools.shell.run_shell import make_run_shell_tool
from potagent.tools.spec import TodoItem, ToolExecutionResult, ToolSpec
from potagent.tools.todo.todo_write import make_todo_write_tool
from potagent.tools.web.web_fetch import make_web_fetch_tool
from potagent.tools.web.web_search import make_web_search_tool


class ToolRegistry:
    """Registry mapping tool names to OpenAI schemas and workspace handlers."""

    def __init__(self, *, read_only: bool = False) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.todos: list[TodoItem] = []
        self.read_only: bool = read_only

    def set_todos(self, items: Sequence[TodoItem]) -> None:
        """Replace the active todo checklist."""
        self.todos = list(items)

    def clear_todos(self) -> None:
        """Clear the active todo checklist."""
        self.todos = []

    def register(self, spec: ToolSpec) -> None:
        """Register or replace a tool specification."""
        self._tools[spec.name] = spec

    def _unknown_tool(self, name: str) -> str:
        """The error for a tool that doesn't exist, with the likeliest meant one."""
        names = [spec.name for spec in self.list_tools()]
        message = f"Error: unknown tool {name!r}."
        if close := difflib.get_close_matches(name.lower(), names, n=1, cutoff=0.6):
            message += f" Did you mean {close[0]}?"
        return f"{message} Tools: {', '.join(names)}"

    def list_tools(self) -> list[ToolSpec]:
        """Return active tools in registration order (read-only omits write/exec)."""
        return [
            spec
            for spec in self._tools.values()
            if not self.read_only or spec.risk == "read"
        ]

    def guidelines(self) -> list[str]:
        """Deduplicated selection rules from active tools, in registration order."""
        seen: set[str] = set()
        out: list[str] = []
        for spec in self.list_tools():
            for guideline in spec.guidelines:
                if guideline not in seen:
                    seen.add(guideline)
                    out.append(guideline)
        return out

    def schemas(self) -> list[dict[str, Any]]:
        """Export OpenAI/llama.cpp function tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self.list_tools()
        ]

    def execute(
        self,
        name: str,
        arguments_raw: str,
        *,
        is_cancelled: Callable[[], bool] | None = None,
        on_output: Callable[[str], None] | None = None,
    ) -> ToolExecutionResult:
        """Parse JSON arguments and invoke the named tool safely."""
        spec = self._tools.get(name)
        if spec is None:
            return ToolExecutionResult(self._unknown_tool(name), is_error=True)
        if self.read_only and spec.risk != "read":
            return ToolExecutionResult(
                f"Error: tool {name!r} is disabled in read-only mode",
                is_error=True,
            )

        try:
            args = _parse_arguments(arguments_raw)
            if spec.prepare is not None:
                args = spec.prepare(args)
            args = check_arguments(spec.name, spec.parameters, args)
        except ArgumentError as exc:
            return ToolExecutionResult(f"Error: {exc}", is_error=True)

        handler_kwargs: dict[str, Any] = {}
        if spec.supports_cancel:
            handler_kwargs["is_cancelled"] = is_cancelled
        if spec.supports_output_stream and on_output is not None:
            handler_kwargs["on_output"] = on_output

        def _call() -> ToolExecutionResult:
            try:
                output = spec.handler(args, **handler_kwargs)
            except Exception as exc:
                return ToolExecutionResult(f"Error: {exc}", is_error=True)
            if isinstance(output, ToolExecutionResult):
                return output
            return ToolExecutionResult(output=output, is_error=False)

        if is_cancelled is None or spec.supports_cancel:
            return _call()
        return _call_abandonable(_call, is_cancelled)


def _parse_arguments(raw: str) -> dict[str, Any]:
    """The arguments of a call as a dict; ArgumentError when they aren't one."""
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        # Some models encode the arguments twice, as a JSON string
        if isinstance(parsed, str):
            parsed = json.loads(parsed)
    except json.JSONDecodeError as exc:
        raise ArgumentError(f"invalid JSON arguments: {exc}") from None
    if not isinstance(parsed, dict):
        raise ArgumentError("tool arguments must be a JSON object")
    return parsed


def _call_abandonable(
    call: Callable[[], ToolExecutionResult],
    is_cancelled: Callable[[], bool],
) -> ToolExecutionResult:
    """Run a tool that cannot be interrupted, but stop waiting on cancel.

    The handler runs on a daemon thread. On cancellation the caller gets a
    cancelled result immediately and the handler is left to finish (or time
    out) in the background, so the user is never stuck behind a slow tool.
    """
    result: list[ToolExecutionResult] = []
    done = threading.Event()

    def _target() -> None:
        try:
            result.append(call())
        finally:
            done.set()

    threading.Thread(target=_target, daemon=True).start()
    while not done.wait(0.02):
        if is_cancelled():
            return ToolExecutionResult("[cancelled by user]", is_error=True)
    if result:
        return result[0]
    return ToolExecutionResult("Error: tool failed unexpectedly", is_error=True)


def build_default_registry(
    workspace: Path,
    *,
    enable_web: bool = True,
    read_only: bool = False,
) -> ToolRegistry:
    """Create the default workspace-scoped tool registry."""
    root = workspace.resolve()
    registry = ToolRegistry(read_only=read_only)
    specs = [
        make_list_dir_tool(root),
        make_read_file_tool(root),
        make_write_file_tool(root),
        make_edit_file_tool(root),
        make_glob_tool(root),
        make_grep_tool(root),
        make_todo_write_tool(registry.set_todos),
        make_run_shell_tool(root),
    ]
    if enable_web:
        specs.extend(
            [
                make_web_search_tool(),
                make_web_fetch_tool(),
            ]
        )
    for spec in specs:
        registry.register(spec)
    return registry
