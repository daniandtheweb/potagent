"""UI-agnostic multi-step agent loop for tool-calling turns."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from potagent.compaction import (
    DEFAULT_COMPACT_THRESHOLD,
    DEFAULT_KEEP_RECENT_RATIO,
    estimate_messages_tokens,
    estimate_tools_tokens,
    is_context_overflow_error,
    maybe_auto_compact,
)
from potagent.images import build_tool_content, without_images
from potagent.providers.events import (
    ReasoningDelta,
    StreamDone,
    TextDelta,
    ToolCallDelta,
    UsageProgress,
    UsageStats,
)
from potagent.providers.llamacpp.client import LlamaClient
from potagent.providers.types import LlamaAPIError, StreamCancel
from potagent.skills import Skill, skills_prompt_section
from potagent.tools.registry import ToolRegistry
from potagent.tools.spec import TodoItem, ToolExecutionResult


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Assembled tool invocation emitted by an assistant step."""

    id: str
    name: str
    arguments_raw: str


@dataclass(frozen=True, slots=True)
class AgentStepStart:
    """Indicates the start of an LLM streaming step inside an agent turn."""

    step: int


@dataclass(frozen=True, slots=True)
class StepStreamFinished:
    """Completed assistant stream step prior to tool execution or return."""

    step: int
    reasoning: str
    text: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str | None
    usage: UsageStats | None


@dataclass(frozen=True, slots=True)
class ToolCallStarted:
    """Emitted just before invoking a requested tool."""

    call: ToolCall


@dataclass(frozen=True, slots=True)
class ToolCallFinished:
    """Emitted after executing a tool call and appending its result."""

    call: ToolCall
    output: str
    is_error: bool


@dataclass(frozen=True, slots=True)
class TodoUpdated:
    """Emitted when the agent updates the live todo checklist."""

    todos: tuple[TodoItem, ...]


@dataclass(frozen=True, slots=True)
class ContextCompacted:
    """Emitted when conversation history is compacted during a turn."""

    stage: str
    tokens_before: int
    tokens_after: int
    messages_before: int
    messages_after: int
    summary: str = ""


@dataclass(frozen=True, slots=True)
class AgentTurnDone:
    """Terminal event emitted when the agent loop finishes or is cancelled."""

    finish_reason: str | None
    steps: int
    usage: UsageStats | None = None


AgentEvent = (
    AgentStepStart
    | ReasoningDelta
    | TextDelta
    | ToolCallDelta
    | UsageProgress
    | StepStreamFinished
    | ToolCallStarted
    | ToolCallFinished
    | TodoUpdated
    | ContextCompacted
    | AgentTurnDone
)


def read_instructions_file(path: Path | None) -> str | None:
    """Stripped text of an instructions file, or None if missing or empty."""
    if path is None or not path.is_file():
        return None
    try:
        content = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return content or None


BUILTIN_PROMPT = """\
# Potagent

You are an LLM running in Potagent, a coding agent harness.

Help users accomplish their goals.

- Be concise in your responses.
- Show file paths clearly.
- Investigate unfamiliar files before overwriting them.
- Cite only what you directly observed.
"""


def _same_file(a: Path | None, b: Path | None) -> bool:
    """True when two optional paths resolve to the same existing file."""
    if a is None or b is None:
        return False
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def resolve_project_instructions(
    project_agents_file: Path | None,
    project_claude_file: Path | None,
    *,
    agents_file: Path | None = None,
) -> tuple[Path, str] | None:
    """Workspace instruction file: AGENTS.md wins, CLAUDE.md is the fallback.

    A candidate that is the user-level agents_file (the workspace is the
    config directory) is skipped, as it is already loaded as user instructions.
    """
    for path in (project_agents_file, project_claude_file):
        if path is None or _same_file(path, agents_file):
            continue
        text = read_instructions_file(path)
        if text is not None:
            return path, text
    return None


def _compose_system_prompt(
    workspace: Path,
    *,
    registry: ToolRegistry | None,
    user_txt: str | None,
    project: tuple[Path, str] | None,
    skills: Sequence[Skill] = (),
) -> str:
    """Assemble built-in prompt, tool guidance, skills, and instructions files."""
    parts = [
        BUILTIN_PROMPT.strip(),
        f"Active workspace directory: {workspace.resolve()}",
    ]

    if registry is not None:
        guidelines = registry.guidelines()
        if guidelines:
            bullets = "\n".join(f"- {g}" for g in guidelines)
            parts.append(f"# Tool Usage\n{bullets}")
        # Skills are read with read_file, so they come with the tools
        if skills_section := skills_prompt_section(skills):
            parts.append(skills_section)

    if user_txt:
        parts.append(f"# User Instructions\n{user_txt}")

    if project is not None:
        proj_path, proj_txt = project
        parts.append(f"# Project Instructions ({proj_path.name})\n{proj_txt}")

    return "\n\n".join(parts)


def default_system_prompt(
    workspace: Path,
    *,
    registry: ToolRegistry | None = None,
    agents_file: Path | None = None,
    project_agents_file: Path | None = None,
    project_claude_file: Path | None = None,
    skills: Sequence[Skill] = (),
) -> str:
    """Compose the built-in prompt, tool guidance, skills, and instructions files."""
    return _compose_system_prompt(
        workspace,
        registry=registry,
        user_txt=read_instructions_file(agents_file),
        project=resolve_project_instructions(
            project_agents_file, project_claude_file, agents_file=agents_file
        ),
        skills=skills,
    )


def implicit_system_prompt(
    messages: list[dict[str, Any]],
    workspace: Path | None,
    *,
    tools_enabled: bool,
    registry: ToolRegistry | None = None,
    agents_file: Path | None = None,
    project_agents_file: Path | None = None,
    project_claude_file: Path | None = None,
    skills: Sequence[Skill] = (),
) -> str | None:
    """Return the system prompt prepended to a request, or None if none is.

    This is the single rule shared by the agent loop and the /context view:
    nothing is added when the history already has a system message, and in
    chat-only mode a prompt is added only when an instructions file has
    actual content.
    """
    if workspace is None or any(m.get("role") == "system" for m in messages):
        return None
    user_txt = read_instructions_file(agents_file)
    project = resolve_project_instructions(
        project_agents_file, project_claude_file, agents_file=agents_file
    )
    if not tools_enabled and user_txt is None and project is None:
        return None
    return _compose_system_prompt(
        workspace,
        registry=registry if tools_enabled else None,
        user_txt=user_txt,
        project=project,
        skills=skills,
    )


@dataclass(frozen=True, slots=True)
class _StepResult:
    """Assembled output of a single streamed assistant step."""

    reasoning: str
    text: str
    calls: tuple[ToolCall, ...]
    finish_reason: str | None
    usage: UsageStats | None


def _accumulate_tool_call_delta(
    pending_calls: dict[int, dict[str, str]],
    event: ToolCallDelta,
) -> None:
    entry = pending_calls.setdefault(
        event.index,
        {"id": "", "name": "", "arguments": ""},
    )
    if event.id:
        entry["id"] = event.id
    if event.name:
        entry["name"] += event.name
    if event.arguments_delta:
        entry["arguments"] += event.arguments_delta


def _serialize_tool_calls(calls: tuple[ToolCall, ...]) -> list[dict[str, Any]]:
    return [
        {
            "id": c.id,
            "type": "function",
            "function": {
                "name": c.name,
                "arguments": c.arguments_raw or "{}",
            },
        }
        for c in calls
    ]


def close_dangling_tool_calls(
    messages: list[dict[str, Any]],
    *,
    note: str = "[cancelled by user]",
) -> int:
    """Append placeholder results for trailing tool calls left unanswered.

    An interrupt that unwinds the turn mid-tool leaves an assistant
    ``tool_calls`` message without matching ``tool`` results, which servers
    reject on the next request. Returns the number of results appended.
    """
    idx = len(messages) - 1
    answered: set[str] = set()
    while idx >= 0 and messages[idx].get("role") == "tool":
        answered.add(str(messages[idx].get("tool_call_id") or ""))
        idx -= 1
    if idx < 0 or messages[idx].get("role") != "assistant":
        return 0
    tool_calls = messages[idx].get("tool_calls")
    if not isinstance(tool_calls, list):
        return 0

    added = 0
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        call_id = str(tc.get("id") or "")
        if call_id in answered:
            continue
        fn = tc.get("function")
        name = str(fn.get("name") or "") if isinstance(fn, dict) else ""
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": note,
            }
        )
        added += 1
    return added


class _AgentTurnRunner:
    """Stateful orchestrator for a single multi-step agent turn."""

    def __init__(
        self,
        client: LlamaClient,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        registry: ToolRegistry | None = None,
        workspace: Path | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cancel: StreamCancel | None = None,
        agents_file: Path | None = None,
        project_agents_file: Path | None = None,
        project_claude_file: Path | None = None,
        extra_body: dict[str, Any] | None = None,
        preserve_thinking: bool = False,
        n_ctx: int | None = None,
        auto_compact: bool = True,
        compact_threshold: float = DEFAULT_COMPACT_THRESHOLD,
        keep_recent_ratio: float = DEFAULT_KEEP_RECENT_RATIO,
        on_tool_output: Callable[[ToolCall, str], None] | None = None,
        vision: bool | None = None,
        skills: Sequence[Skill] = (),
    ) -> None:
        self.client = client
        self.messages = messages
        self.model = model
        self.registry = registry
        self.workspace = workspace
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cancel = cancel
        self.agents_file = agents_file
        self.project_agents_file = project_agents_file
        self.project_claude_file = project_claude_file
        self.extra_body = extra_body
        self.preserve_thinking = preserve_thinking
        self.n_ctx = n_ctx
        self.auto_compact = auto_compact
        self.compact_threshold = compact_threshold
        self.keep_recent_ratio = keep_recent_ratio
        self.on_tool_output = on_tool_output
        self.vision = vision
        self.skills = skills

        self._tool_schemas = registry.schemas() if registry is not None else []
        self._sys_prefix = self._build_system_prefix()
        # Same parts /context adds on top of messages: system prompt + tool defs.
        self._overhead_tokens = estimate_messages_tokens(
            self._sys_prefix
        ) + estimate_tools_tokens(self._tool_schemas)
        self._last_usage: UsageStats | None = None
        self._last_prompt_tokens = 0
        self._step_streamed_any = False

    def _build_system_prefix(self) -> list[dict[str, Any]]:
        content = implicit_system_prompt(
            self.messages,
            self.workspace,
            tools_enabled=bool(self._tool_schemas),
            registry=self.registry,
            agents_file=self.agents_file,
            project_agents_file=self.project_agents_file,
            project_claude_file=self.project_claude_file,
            skills=self.skills,
        )
        return [{"role": "system", "content": content}] if content else []

    def _is_cancelled(self) -> bool:
        return self.cancel is not None and self.cancel.is_cancelled

    def _done(self, finish_reason: str | None, step: int) -> AgentTurnDone:
        return AgentTurnDone(
            finish_reason=finish_reason,
            steps=step,
            usage=self._last_usage,
        )

    def _build_assistant_msg(
        self,
        content: str,
        reasoning: str,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if self.preserve_thinking and reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls is not None:
            msg["tool_calls"] = tool_calls
        return msg

    def _maybe_compact(
        self,
        todos: tuple[TodoItem, ...],
        *,
        force: bool = False,
    ) -> ContextCompacted | None:
        if not self.auto_compact:
            return None
        if not force and (self.n_ctx is None or self.n_ctx <= 0):
            return None
        compact_res = maybe_auto_compact(
            self.client,
            self.messages,
            n_ctx=self.n_ctx,
            current_tokens=self._last_prompt_tokens,
            overhead_tokens=self._overhead_tokens,
            threshold=self.compact_threshold,
            keep_recent_ratio=self.keep_recent_ratio,
            model=self.model,
            todos=todos,
            cancel=self.cancel,
            force=force,
        )
        if not compact_res.compacted:
            return None
        self._last_prompt_tokens = compact_res.tokens_after
        return ContextCompacted(
            stage=compact_res.stage,
            tokens_before=compact_res.tokens_before,
            tokens_after=compact_res.tokens_after,
            messages_before=compact_res.messages_before,
            messages_after=compact_res.messages_after,
            summary=compact_res.summary,
        )

    def _stream_once(self, step: int) -> Generator[AgentEvent, None, _StepResult]:
        req_messages = [*self._sys_prefix, *self.messages]
        if self.vision is False:
            # A model without vision rejects images: send only their labels.
            # The history keeps them for a later model that can see.
            req_messages = without_images(req_messages)
        reasoning_parts: list[str] = []
        text_parts: list[str] = []
        pending_calls: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        step_usage: UsageStats | None = None

        for event in self.client.stream_chat(
            req_messages,
            model=self.model,
            tools=self._tool_schemas or None,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            extra_body=self.extra_body,
            cancel=self.cancel,
        ):
            # A token count alone is not output: the step can still be
            # retried after a context overflow
            if not isinstance(event, UsageProgress):
                self._step_streamed_any = True
            match event:
                case ReasoningDelta():
                    reasoning_parts.append(event.text)
                    yield event
                case TextDelta():
                    text_parts.append(event.text)
                    yield event
                case ToolCallDelta():
                    _accumulate_tool_call_delta(pending_calls, event)
                    yield event
                case UsageProgress():
                    yield event
                case StreamDone():
                    finish_reason = event.finish_reason
                    if event.usage is not None:
                        step_usage = event.usage
                        self._last_usage = event.usage

        if step_usage is not None and step_usage.total_tokens > 0:
            self._last_prompt_tokens = step_usage.total_tokens

        calls = tuple(
            ToolCall(
                id=pending_calls[idx]["id"] or f"call_{step}_{idx}",
                name=pending_calls[idx]["name"],
                arguments_raw=pending_calls[idx]["arguments"],
            )
            for idx in sorted(pending_calls)
        )
        return _StepResult(
            reasoning="".join(reasoning_parts),
            text="".join(text_parts),
            calls=calls,
            finish_reason=finish_reason,
            usage=step_usage,
        )

    def _stream_step_with_retry(
        self,
        step: int,
        todos: tuple[TodoItem, ...],
    ) -> Generator[AgentEvent, None, _StepResult]:
        overflow_retried = False
        while True:
            self._step_streamed_any = False
            try:
                return (yield from self._stream_once(step))
            except LlamaAPIError as exc:
                if (
                    self._step_streamed_any
                    or overflow_retried
                    or not self.auto_compact
                    or not is_context_overflow_error(exc)
                ):
                    raise
                overflow_retried = True
                compacted = self._maybe_compact(todos, force=True)
                if compacted is None:
                    raise
                yield compacted

    def _invoke_tool(self, call: ToolCall) -> ToolExecutionResult:
        if self.registry is None:
            return ToolExecutionResult("Error: tools are disabled", is_error=True)
        cancel = self.cancel
        cancel_cb = (lambda: cancel.is_cancelled) if cancel is not None else None
        on_tool_output = self.on_tool_output
        output_cb = (
            (lambda text, c=call: on_tool_output(c, text))
            if on_tool_output is not None
            else None
        )
        return self.registry.execute(
            call.name,
            call.arguments_raw,
            is_cancelled=cancel_cb,
            on_output=output_cb,
        )

    def _execute_tool_calls(
        self,
        calls: tuple[ToolCall, ...],
    ) -> Generator[AgentEvent, None, bool]:
        for idx, call in enumerate(calls):
            if self._is_cancelled():
                for rem in calls[idx:]:
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": rem.id,
                            "name": rem.name,
                            "content": "[cancelled by user]",
                        }
                    )
                return True

            yield ToolCallStarted(call=call)
            result = self._invoke_tool(call)
            output = result.output
            images = result.images
            if images and self.vision is False:
                # Say so in the result, or the model would describe an
                # image it never saw.
                output = f"{output}\n[not shown: this model has no vision support]"
                images = ()
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": build_tool_content(output, images),
                }
            )
            yield ToolCallFinished(
                call=call,
                output=output,
                is_error=result.is_error,
            )
            if (
                self.registry is not None
                and call.name == "todo_write"
                and not result.is_error
            ):
                yield TodoUpdated(todos=tuple(self.registry.todos))

        return self._is_cancelled()

    def run(self) -> Iterator[AgentEvent]:
        for step in itertools.count(1):
            todos_snap = tuple(self.registry.todos) if self.registry is not None else ()
            if (compacted := self._maybe_compact(todos_snap)) is not None:
                yield compacted

            yield AgentStepStart(step=step)
            step_res = yield from self._stream_step_with_retry(step, todos_snap)

            yield StepStreamFinished(
                step=step,
                reasoning=step_res.reasoning,
                text=step_res.text,
                tool_calls=step_res.calls,
                finish_reason=step_res.finish_reason,
                usage=step_res.usage,
            )

            is_cancelled = step_res.finish_reason == "cancelled" or self._is_cancelled()
            if is_cancelled or not step_res.calls:
                if step_res.text or (self.preserve_thinking and step_res.reasoning):
                    self.messages.append(
                        self._build_assistant_msg(step_res.text, step_res.reasoning)
                    )
                done_reason = "cancelled" if is_cancelled else step_res.finish_reason
                yield self._done(done_reason, step)
                return

            self.messages.append(
                self._build_assistant_msg(
                    step_res.text,
                    step_res.reasoning,
                    tool_calls=_serialize_tool_calls(step_res.calls),
                )
            )
            if (yield from self._execute_tool_calls(step_res.calls)):
                yield self._done("cancelled", step)
                return


def run_agent_turn(
    client: LlamaClient,
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    registry: ToolRegistry | None = None,
    workspace: Path | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    cancel: StreamCancel | None = None,
    agents_file: Path | None = None,
    project_agents_file: Path | None = None,
    project_claude_file: Path | None = None,
    extra_body: dict[str, Any] | None = None,
    preserve_thinking: bool = False,
    n_ctx: int | None = None,
    auto_compact: bool = True,
    compact_threshold: float = DEFAULT_COMPACT_THRESHOLD,
    keep_recent_ratio: float = DEFAULT_KEEP_RECENT_RATIO,
    on_tool_output: Callable[[ToolCall, str], None] | None = None,
    vision: bool | None = None,
    skills: Sequence[Skill] = (),
) -> Iterator[AgentEvent]:
    """Run LLM + tool-call iterations until completion or cancellation."""
    yield from _AgentTurnRunner(
        client,
        messages,
        model=model,
        registry=registry,
        workspace=workspace,
        temperature=temperature,
        max_tokens=max_tokens,
        cancel=cancel,
        agents_file=agents_file,
        project_agents_file=project_agents_file,
        project_claude_file=project_claude_file,
        extra_body=extra_body,
        preserve_thinking=preserve_thinking,
        n_ctx=n_ctx,
        auto_compact=auto_compact,
        compact_threshold=compact_threshold,
        keep_recent_ratio=keep_recent_ratio,
        on_tool_output=on_tool_output,
        vision=vision,
        skills=skills,
    ).run()
