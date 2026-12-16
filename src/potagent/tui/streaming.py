"""Streaming turn orchestration, compaction runner, and live worker polling."""

from __future__ import annotations

import select
import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from potagent.agent import (
    AgentEvent,
    AgentStepStart,
    AgentTurnDone,
    ContextCompacted,
    StepStreamFinished,
    TodoUpdated,
    ToolCallFinished,
    ToolCallStarted,
    run_agent_turn,
)
from potagent.compaction import CompactionResult, compact_messages
from potagent.context_view import format_context_view
from potagent.providers.events import (
    ReasoningDelta,
    TextDelta,
    ToolCallDelta,
    UsageProgress,
    UsageStats,
)
from potagent.providers.llamacpp.thinking import (
    build_thinking_extra_body,
    resolve_effective_preserve,
)
from potagent.providers.models import model_vision
from potagent.providers.types import LlamaError, StreamCancel
from potagent.sessions import TurnProgress
from potagent.skills import SkillError, collapse_skill_block, expand_skill_command
from potagent.tools.formatting import format_tool_args_preview
from potagent.tools.todo.todo_write import is_finished
from potagent.tree import ChatEntry, TreeNode, summarize_turn
from potagent.tui.attachments import resolve_prompt
from potagent.tui.mouse import autoscroll_selection
from potagent.ui.ansi import (
    DIM,
    GRAY,
    RED,
    YELLOW,
    format_compact_tokens,
    format_elapsed,
)
from potagent.ui.input import TTYKeyReader

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI

# Keys that move the chat, still read while a reply is streamed
SCROLL_KEYS = ("page_up", "page_down", "ctrl+end")


def wait_for_worker(
    tui: InlineTUI, thread: threading.Thread, cancel: StreamCancel
) -> None:
    """Poll stdin while a worker thread runs: Esc/Ctrl+C, scroll keys, mouse."""
    reader = tui._tty_reader or TTYKeyReader(sys.stdin.fileno(), tui._resize_flag, None)
    last_spin = time.monotonic()
    while thread.is_alive():
        if not reader.has_pending():
            select.select([reader.fd], [], [], 0.02)
        if not thread.is_alive():
            break
        now_spin = time.monotonic()
        drawn = False
        while (ev := reader.poll_next(check_wake=False)) is not None:
            kind, val = ev
            if kind in ("esc", "ctrl+c"):
                cancel.cancel()
                return
            if kind == "resize":
                tui._selection = None
            if kind in SCROLL_KEYS:
                tui._selection = None
                tui._selecting = False
                tui._handle_nav_key(kind)
            if kind in ("resize", *SCROLL_KEYS) or (
                kind == "mouse" and tui._handle_mouse(val)
            ):
                tui._draw_footer()
                drawn = True
                last_spin = time.monotonic()
            if not thread.is_alive():
                break
        if thread.is_alive() and autoscroll_selection(tui):
            tui._draw_footer()
            drawn = True
            last_spin = time.monotonic()
        if not drawn and thread.is_alive() and now_spin - last_spin >= 0.15:
            last_spin = now_spin
            with tui._render_lock:
                tui._activity_tick += 1
            tui._draw_footer()


class ServerCallCancelled(LlamaError):
    """Raised when the user pressed Esc while a server request was pending."""

    def __init__(self) -> None:
        super().__init__("request cancelled")


def run_server_call(tui: InlineTUI, fn: Callable[[], Any], *, note: str) -> Any:
    """Run a blocking llama-server request without freezing the UI.

    With a real terminal the request runs on a daemon thread while the main
    thread keeps drawing and reading keys; Esc or Ctrl+C stops waiting and
    raises ServerCallCancelled (the abandoned request ends on its own
    timeout). With a scripted key reader the call simply runs inline.
    """
    if not tui._poll_stdin:
        return fn()

    result: list[Any] = []
    error: list[BaseException] = []

    def _target() -> None:
        try:
            result.append(fn())
        except BaseException as exc:  # re-raised on the calling thread
            error.append(exc)

    cancel = StreamCancel()
    shown_note = f"{note} (Esc to stop)"
    with tui._render_lock:
        prev_note = tui._status_note
        tui._status_note = shown_note
    tui._draw_footer()
    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    try:
        wait_for_worker(tui, thread, cancel)
    finally:
        with tui._render_lock:
            if tui._status_note == shown_note:
                tui._status_note = prev_note

    if thread.is_alive():
        raise ServerCallCancelled
    if error:
        raise error[0]
    return result[0]


def _apply_compaction_result(
    tui: InlineTUI, new_msgs: list[dict[str, Any]], res: CompactionResult
) -> None:
    entry_start = len(tui._chat_entries)
    with tui._render_lock:
        tui.messages[:] = new_msgs
        tui.last_total_tokens = res.tokens_after
        tui._append_chat(
            tui._c(
                YELLOW,
                f"[compacted: {res.tokens_before:,} -> {res.tokens_after:,} "
                f"est. tokens ({res.messages_before} -> "
                f"{res.messages_after} msgs)]",
            ),
        )
        ctx_body = format_context_view(
            tui.messages,
            mode="overview",
            n_ctx=tui.n_ctx,
            reported_tokens=res.tokens_after,
            auto_compact=tui.config.auto_compact,
            compact_threshold=tui.config.compact_threshold,
            implicit_system_prompt=tui._implicit_system_prompt(),
            tool_schemas=tui._active_tool_schemas(),
        )
        tui._append_context(
            title=(
                f"Compacted context ({res.messages_after} msgs · "
                f"{res.tokens_after:,} est. tok)"
            ),
            body=ctx_body,
            collapsed=False,
        )
        tui._append_chat("")
        comp_node = tui._tree.record_compaction(
            summary=res.summary,
            messages=tui.messages,
            chat_entries=tui._chat_entries,
            next_entry_id=tui._next_entry_id,
            total_tokens=res.tokens_after,
            model=tui.active_model,
        )
        if tui._session is not None:
            try:
                tui._session.append_compaction(
                    comp_node,
                    chat_entries_delta=tui._chat_entries[entry_start:],
                )
            except (OSError, ValueError) as exc:
                tui._append_chat(
                    tui._c(YELLOW, f"[warning] Failed to save session: {exc}"), ""
                )


def run_compact(tui: InlineTUI, *, focus: str = "", poll_stdin: bool = False) -> None:
    """Compact conversation history interactively via the active model."""
    if not any(m.get("role") != "system" for m in tui.messages):
        tui._append_chat(tui._c(DIM, "Nothing to compact yet."), "")
        return

    cancel = StreamCancel()
    turn_start = tui._clock_fn()
    with tui._render_lock:
        tui._status_note = "Compacting context... (Esc to stop)"
        tui._active_activity = "Compacting context..."
        tui._activity_started_at = turn_start
        tui._activity_tick = 0
    tui._draw_footer()

    result_holder: list[tuple[list[dict[str, Any]], CompactionResult] | None] = [None]
    error_holder: list[LlamaError | None] = [None]
    todos_snap = tuple(tui._todos)

    def _worker() -> None:
        try:
            result_holder[0] = compact_messages(
                tui.client,
                tui.messages,
                model=tui.active_model,
                focus=focus,
                keep_recent_tokens=0,
                todos=todos_snap,
                cancel=cancel,
            )
        except LlamaError as exc:
            error_holder[0] = exc

    if poll_stdin:
        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        wait_for_worker(tui, thread, cancel)
        thread.join()
    else:
        _worker()

    with tui._render_lock:
        tui._active_activity = None
        tui._activity_started_at = 0.0
        tui._active_tool_entry = None
        tui._active_tool_started_at = 0.0
        tui._status_note = None

    if error_holder[0] is not None:
        tui._append_chat(tui._c(RED, f"[error] {error_holder[0]}"), "")
        return
    if cancel.is_cancelled or result_holder[0] is None:
        tui._append_chat(tui._c(DIM, "[compaction cancelled]"), "")
        return

    new_msgs, res = result_holder[0]
    if not res.compacted:
        tui._append_chat(tui._c(DIM, "Nothing to compact."), "")
        return
    _apply_compaction_result(tui, new_msgs, res)


class _StreamTurnRunner:
    """Coordinates a single TUI user turn across worker streaming and frame draws."""

    def __init__(self, tui: InlineTUI, prompt_text: str, *, poll_stdin: bool) -> None:
        self.tui = tui
        # The prompt as shown ("[Image #1]" for a chip) and as sent. A
        # /skill:name prompt sends the skill's instructions but shows only
        # the command.
        shown, self._user_content = resolve_prompt(tui, prompt_text)
        self.user_text = collapse_skill_block(shown)
        self.poll_stdin = poll_stdin

        self._cancel = StreamCancel()
        self._registry = tui._tools if tui._tools_enabled else None
        self._turn_entry_start = 0
        self._msg_start_len = 0
        self._turn_start = 0.0

        self._reasoning_parts: list[str] = []
        self._assistant_parts: list[str] = []
        self._streaming_calls: dict[int, dict[str, str]] = {}
        self._stream_tool_collapsed_queue: list[bool] = []
        self._active_tool_entry: ChatEntry | None = None
        self._active_tool_start = 0.0
        self._usage: UsageStats | None = None
        self._finish_reason: str | None = None
        self._error: LlamaError | None = None
        self._compacted_in_turn = False
        self._turn_tool_count = 0
        self._last_assistant_text = ""
        # The prompt's tree node, added when it is sent, and its reply's ID
        self._user_node: TreeNode | None = None
        self._reply_id = 0
        self._last_save = 0.0
        self._save_warned = False

        self._last_draw = 0.0
        self._gen_start: float | None = None
        self._gen_chunks = 0
        self._last_tg_update = 0.0

    def _prepare_turn(self) -> None:
        tui = self.tui
        with tui._render_lock:
            if is_finished(tui._todos):
                tui._todos.clear()
                tui._tools.clear_todos()
        self._turn_entry_start = len(tui._chat_entries)
        tui._append_user(self.user_text)
        self._msg_start_len = len(tui.messages)
        tui.messages.append({"role": "user", "content": self._user_content})
        with tui._render_lock:
            self._user_node, self._reply_id = tui._tree.begin_turn(
                user_text=self.user_text, model=tui.active_model
            )
        self._save_progress()
        self._turn_start = tui._clock_fn()
        tui._status_note = "Generating... (Esc to stop)"
        tui._clear_stream_buffers()
        tui._active_activity = "Waiting for model..."
        tui._activity_started_at = self._turn_start
        tui._activity_tick = 0
        tui._draw_footer()

    def _on_tool_output(self, _call: Any, live_output: str) -> None:
        with self.tui._render_lock:
            if self._active_tool_entry is not None:
                self._active_tool_entry.tool_output = live_output
        self.tui._draw_footer()

    def _on_step_start(self, event: AgentStepStart) -> None:
        tui = self.tui
        with tui._render_lock:
            self._reasoning_parts.clear()
            self._assistant_parts.clear()
            self._streaming_calls.clear()
            self._stream_tool_collapsed_queue.clear()
            tui._clear_stream_buffers()
            self._gen_start = None
            self._gen_chunks = 0
            self._last_tg_update = 0.0
            tui._active_activity = (
                "Waiting for model..."
                if event.step == 1
                else f"Step {event.step}: waiting for model..."
            )
            tui._status_note = (
                "Generating... (Esc to stop)"
                if event.step == 1
                else f"Agent step {event.step}... (Esc to stop)"
            )
        if event.step > 1:
            tui._draw_footer()

    def _on_tool_call_delta(self, event: ToolCallDelta) -> None:
        entry = self._streaming_calls.setdefault(
            event.index,
            {"name": "", "arguments": ""},
        )
        if event.name:
            entry["name"] += event.name
        if event.arguments_delta:
            entry["arguments"] += event.arguments_delta
        call_name = entry["name"] or "tool"
        args_prev = format_tool_args_preview(entry["arguments"], max_len=48)
        if args_prev:
            act = (
                f"Calling {call_name}({args_prev}) — {len(entry['arguments']):,} chars"
            )
        elif entry["arguments"]:
            act = f"Calling {call_name} ({len(entry['arguments']):,} chars)"
        else:
            act = f"Calling {call_name}..."
        with self.tui._render_lock:
            self.tui._active_activity = act
            self.tui._streaming_tool_calls = [
                (
                    self._streaming_calls[k]["name"],
                    self._streaming_calls[k]["arguments"],
                )
                for k in sorted(self._streaming_calls)
            ]

    def _record_step_usage(self, usage: UsageStats | None) -> None:
        if usage is not None:
            if usage.total_tokens:
                self.tui.last_total_tokens = usage.total_tokens
            if usage.prompt_per_second:
                self.tui.last_prompt_per_sec = usage.prompt_per_second
            if usage.predicted_per_second:
                self.tui.last_tok_per_sec = usage.predicted_per_second
        now = time.monotonic()
        if (
            self._gen_start is not None
            and self._gen_chunks >= 2
            and now > self._gen_start
            and (usage is None or not usage.predicted_per_second)
        ):
            self.tui.last_tok_per_sec = self._gen_chunks / (now - self._gen_start)

    def _on_step_finished(self, event: StepStreamFinished) -> None:
        tui = self.tui
        self._record_step_usage(event.usage)
        with tui._render_lock:
            collapsed = tui._streaming_thinking_collapsed
            r_txt = "".join(self._reasoning_parts)
            self._reasoning_parts.clear()
            self._assistant_parts.clear()
            self._streaming_calls.clear()
            self._stream_tool_collapsed_queue[:] = [
                tui.config.collapse_tools
                ^ (f"stream:t{i}" in tui._toggled_stream_tools)
                for i in range(len(event.tool_calls))
            ]
            tui._clear_stream_buffers()
            if r_txt:
                tui._append_thinking(r_txt, collapsed=collapsed)
                if event.text or event.tool_calls:
                    tui._append_chat("")
            if event.text:
                self._last_assistant_text = event.text
                eid = tui._append_assistant(event.text)
                tui._finalize_stream_code_blocks(eid, event.text)
            else:
                tui._finalize_stream_code_blocks(None, "")
        if not event.tool_calls:
            tui._draw_footer()

    def _on_tool_started(self, event: ToolCallStarted) -> None:
        tui = self.tui
        self._turn_tool_count += 1
        preview = format_tool_args_preview(event.call.arguments_raw, max_len=56)
        init_collapsed = (
            self._stream_tool_collapsed_queue.pop(0)
            if self._stream_tool_collapsed_queue
            else None
        )
        with tui._render_lock:
            self._active_tool_start = tui._clock_fn()
            self._active_tool_entry = tui._append_tool(
                name=event.call.name,
                args_raw=event.call.arguments_raw,
                status="running",
                collapsed=init_collapsed,
            )
            tui._active_tool_entry = self._active_tool_entry
            tui._active_tool_started_at = self._active_tool_start
            tui._active_activity = f"Running {event.call.name}({preview})..."
            tui._status_note = f"Running {event.call.name}... (Esc to stop)"
        tui._draw_footer()

    def _on_tool_finished(self, event: ToolCallFinished) -> None:
        tui = self.tui
        tool_elapsed = max(0.0, tui._clock_fn() - self._active_tool_start)
        with tui._render_lock:
            t_entry = self._active_tool_entry
            self._active_tool_entry = None
            tui._active_tool_entry = None
            tui._active_tool_started_at = 0.0
            status = "error" if event.is_error else "ok"
            if t_entry is not None:
                t_entry.tool_output = event.output
                t_entry.tool_status = status
                t_entry.tool_elapsed = tool_elapsed
            else:
                entry = tui._append_tool(
                    name=event.call.name,
                    args_raw=event.call.arguments_raw,
                    status=status,
                )
                entry.tool_output = event.output
                entry.tool_elapsed = tool_elapsed
            tui._active_activity = f"Finished {event.call.name}"
        tui._refresh_git_info(force=True)
        tui._draw_footer()

    def _on_context_compacted(self, event: ContextCompacted) -> None:
        tui = self.tui
        self._compacted_in_turn = True
        with tui._render_lock:
            tui.last_total_tokens = event.tokens_after
            tui._append_chat(
                tui._c(
                    YELLOW,
                    f"[auto-compacted ({event.stage}): "
                    f"{event.tokens_before:,} -> {event.tokens_after:,} tokens]",
                )
            )
            ctx_body = format_context_view(
                tui.messages,
                mode="overview",
                n_ctx=tui.n_ctx,
                reported_tokens=event.tokens_after,
                auto_compact=tui.config.auto_compact,
                compact_threshold=tui.config.compact_threshold,
                implicit_system_prompt=tui._implicit_system_prompt(),
                tool_schemas=tui._active_tool_schemas(),
            )
            tui._append_context(
                title=(
                    f"Auto-compacted context ({event.stage} · "
                    f"{event.messages_after} msgs · "
                    f"{event.tokens_after:,} est. tok)"
                ),
                body=ctx_body,
                collapsed=True,
            )
            tui._active_activity = "Compacted context, continuing..."
        tui._draw_footer()

    def _handle_event(self, event: AgentEvent) -> bool:
        """Process one agent event; return True iff it is a live stream delta."""
        match event:
            case AgentStepStart():
                self._on_step_start(event)
                return False
            case ReasoningDelta():
                with self.tui._render_lock:
                    self.tui._active_activity = "Thinking..."
                if self.tui.config.show_reasoning:
                    self._reasoning_parts.append(event.text)
                return True
            case TextDelta():
                with self.tui._render_lock:
                    self.tui._active_activity = "Writing response..."
                self._assistant_parts.append(event.text)
                return True
            case ToolCallDelta():
                self._on_tool_call_delta(event)
                return True
            case UsageProgress():
                # Shown by the next frame; not a chunk of generated text
                with self.tui._render_lock:
                    self.tui.last_total_tokens = event.total_tokens
                return False
            case StepStreamFinished():
                self._on_step_finished(event)
                return False
            case ToolCallStarted():
                self._on_tool_started(event)
                return False
            case ToolCallFinished():
                self._on_tool_finished(event)
                return False
            case TodoUpdated():
                with self.tui._render_lock:
                    self.tui._todos = list(event.todos)
                self.tui._draw_footer()
                return False
            case ContextCompacted():
                self._on_context_compacted(event)
                return False
            case AgentTurnDone():
                self._usage = event.usage
                self._finish_reason = event.finish_reason
                return False
        return False

    def _on_stream_chunk(self) -> None:
        now = time.monotonic()
        if self._gen_start is None:
            self._gen_start = now
        self._gen_chunks += 1
        if (
            self._gen_chunks >= 2
            and (now - self._gen_start) >= 0.05
            and (now - self._last_tg_update) >= 0.1
        ):
            self._last_tg_update = now
            self.tui.last_tok_per_sec = self._gen_chunks / (now - self._gen_start)

        if now - self._last_draw >= 0.033:
            self._last_draw = now
            with self.tui._render_lock:
                self.tui._activity_tick += 1
                self.tui._streaming_reasoning = "".join(self._reasoning_parts)
                self.tui._streaming_text = "".join(self._assistant_parts)
            self.tui._draw_footer()

    def _worker(self) -> None:
        tui = self.tui
        try:
            for event in run_agent_turn(
                tui.client,
                tui.messages,
                model=tui.active_model,
                registry=self._registry,
                workspace=tui.config.workspace,
                temperature=tui.config.temperature,
                max_tokens=tui.config.max_tokens,
                cancel=self._cancel,
                agents_file=tui.config.agents_file,
                project_agents_file=tui.config.project_agents_file,
                project_claude_file=tui.config.project_claude_file,
                extra_body=build_thinking_extra_body(
                    tui.config, caps=tui.thinking_caps
                ),
                preserve_thinking=resolve_effective_preserve(
                    tui.config, tui.thinking_caps
                ),
                n_ctx=tui.n_ctx,
                auto_compact=tui.config.auto_compact,
                compact_threshold=tui.config.compact_threshold,
                on_tool_output=self._on_tool_output,
                vision=tui.vision,
                skills=tui._skills.skills,
            ):
                if self._handle_event(event):
                    self._on_stream_chunk()
                if isinstance(event, ToolCallStarted):
                    # A tool can run for long without events: save before it.
                    self._save_progress()
                else:
                    self._maybe_save_progress()
        except LlamaError as exc:
            self._error = exc

    def _clear_streaming_state(self) -> bool:
        tui = self.tui
        with tui._render_lock:
            tui._active_activity = None
            tui._activity_started_at = 0.0
            tui._active_tool_entry = None
            tui._active_tool_started_at = 0.0
            tui._status_note = None
            collapsed_thinking = tui._streaming_thinking_collapsed
            tui._clear_stream_buffers()
            return collapsed_thinking

    def _warn_save_failed(self, exc: Exception) -> None:
        tui = self.tui
        with tui._render_lock:
            tui._append_chat(
                tui._c(YELLOW, f"[warning] Failed to save session: {exc}"), ""
            )

    def _save_progress(self) -> None:
        """Back up the turn so far, with the step being streamed, to disk."""
        tui = self.tui
        session = tui._session
        if session is None or self._user_node is None:
            return
        self._last_save = time.monotonic()
        with tui._render_lock:
            progress = TurnProgress(
                user_node=self._user_node,
                reply_id=self._reply_id,
                messages_delta=tui.messages[self._msg_start_len :],
                chat_entries_delta=tui._chat_entries[self._turn_entry_start :],
                next_entry_id=tui._next_entry_id,
                last_text=self._last_assistant_text,
                partial_reasoning="".join(self._reasoning_parts),
                partial_text="".join(self._assistant_parts),
                thinking_collapsed=tui._streaming_thinking_collapsed,
                total_tokens=tui.last_total_tokens,
                model=tui.active_model,
                tool_count=self._turn_tool_count,
                messages_snapshot=(
                    list(tui.messages) if self._compacted_in_turn else None
                ),
            )
        try:
            session.save_progress(progress)
        except (OSError, ValueError) as exc:
            # One warning per turn; the next backup may still succeed.
            if not self._save_warned:
                self._save_warned = True
                self._warn_save_failed(exc)

    def _maybe_save_progress(self) -> None:
        interval = self.tui.config.checkpoint_interval
        if interval > 0 and time.monotonic() - self._last_save >= interval:
            self._save_progress()

    def _record_turn_in_tree(self, suffix: str = "") -> None:
        tui = self.tui
        if self._user_node is None:
            return
        summary = summarize_turn(self._last_assistant_text, self._turn_tool_count)
        summary = f"{summary}{suffix}"
        with tui._render_lock:
            assistant_node = tui._tree.finish_turn(
                self._user_node,
                self._reply_id,
                assistant_summary=summary,
                messages=tui.messages,
                chat_entries=tui._chat_entries,
                next_entry_id=tui._next_entry_id,
                total_tokens=tui.last_total_tokens,
                model=tui.active_model,
                tool_count=self._turn_tool_count,
            )
            if tui._session is not None:
                try:
                    tui._session.append_turn(
                        self._user_node,
                        assistant_node,
                        messages_delta=tui.messages[self._msg_start_len :],
                        chat_entries_delta=tui._chat_entries[self._turn_entry_start :],
                        messages_snapshot=(
                            tui.messages if self._compacted_in_turn else None
                        ),
                    )
                except (OSError, ValueError) as exc:
                    tui._append_chat(
                        tui._c(YELLOW, f"[warning] Failed to save session: {exc}"),
                        "",
                    )

    def _finish_aborted(
        self,
        *,
        collapsed_thinking: bool,
        rem_reasoning: str,
        rem_text: str,
        notice: str,
        tree_suffix: str,
    ) -> None:
        tui = self.tui
        if not self._compacted_in_turn and len(tui.messages) == self._msg_start_len + 1:
            tui.messages.pop()
        if rem_reasoning:
            tui._append_thinking(rem_reasoning, collapsed=collapsed_thinking)
            if rem_text:
                tui._append_chat("")
        eid: int | None = None
        if rem_text:
            self._last_assistant_text = rem_text
            eid = tui._append_assistant(rem_text)
        tui._finalize_stream_code_blocks(eid, rem_text)
        tui._append_chat(notice, "")
        # Kept even with no reply: the prompt was saved when it was sent.
        self._record_turn_in_tree(tree_suffix)

    def _refresh_router_props(self) -> None:
        tui = self.tui
        if not (
            tui.server.mode == "router"
            and (tui.n_ctx is None or not tui.thinking_caps.known)
            and tui.active_model
        ):
            return
        try:
            model_id = tui.active_model
            props = run_server_call(
                tui,
                lambda: tui.client.get_model_props(
                    model_id, router_mode=True, autoload=False
                ),
                note="Refreshing model info...",
            )
            if props.n_ctx:
                tui.n_ctx = props.n_ctx
            tui.thinking_caps = tui._merge_caps_for_model(
                props.thinking_caps, tui.active_model
            )
            tui.vision = model_vision(props, tui._model_info(tui.active_model))
        except LlamaError:
            pass

    def _format_turn_stats(self, elapsed: float) -> str:
        tui = self.tui
        usage = self._usage
        stats: list[str] = []
        if usage is not None:
            if usage.total_tokens:
                tui.last_total_tokens = usage.total_tokens
            if usage.prompt_per_second:
                tui.last_prompt_per_sec = usage.prompt_per_second
            if usage.predicted_per_second:
                tui.last_tok_per_sec = usage.predicted_per_second

            if usage.total_tokens:
                if tui.n_ctx:
                    ratio = usage.total_tokens / tui.n_ctx
                    tok_color = RED if ratio >= 0.85 else GRAY
                    tok_str = (
                        f"{format_compact_tokens(usage.total_tokens)}/"
                        f"{format_compact_tokens(tui.n_ctx)}"
                    )
                    stats.append(tui._c(tok_color, tok_str))
                else:
                    stats.append(
                        tui._c(GRAY, f"{format_compact_tokens(usage.total_tokens)} tok")
                    )
            if usage.cached_tokens:
                stats.append(
                    tui._c(GRAY, f"cached {format_compact_tokens(usage.cached_tokens)}")
                )
            if usage.prompt_per_second:
                pp_unit = "" if usage.predicted_per_second else " tok/s"
                stats.append(tui._c(GRAY, f"pp {usage.prompt_per_second:.1f}{pp_unit}"))
            if usage.predicted_per_second:
                stats.append(tui._c(GRAY, f"tg {usage.predicted_per_second:.1f} tok/s"))

        stats.append(tui._c(GRAY, format_elapsed(elapsed)))
        return tui._c(GRAY, " · ").join(stats)

    def run(self) -> None:
        """Execute the turn on a worker thread, handle interruptions, and record."""
        tui = self.tui
        self._prepare_turn()

        thread = threading.Thread(target=self._worker, daemon=True)
        thread.start()
        if self.poll_stdin:
            wait_for_worker(tui, thread, self._cancel)
        thread.join()
        tui._refresh_git_info(force=True)

        collapsed_thinking = self._clear_streaming_state()
        rem_reasoning = "".join(self._reasoning_parts)
        rem_text = "".join(self._assistant_parts)
        elapsed = max(0.0, tui._clock_fn() - self._turn_start)

        if self._error is not None:
            self._finish_aborted(
                collapsed_thinking=collapsed_thinking,
                rem_reasoning=rem_reasoning,
                rem_text=rem_text,
                notice=tui._c(RED, f"[error] {self._error}"),
                tree_suffix=" [error]",
            )
            return

        if self._finish_reason == "cancelled":
            self._finish_aborted(
                collapsed_thinking=collapsed_thinking,
                rem_reasoning=rem_reasoning,
                rem_text=rem_text,
                notice=tui._c(DIM, "[interrupted]"),
                tree_suffix=" [interrupted]",
            )
            return

        self._refresh_router_props()
        stats_line = self._format_turn_stats(elapsed)
        if tui.config.show_turn_stats:
            tui._append_stats(stats_line)
        tui._append_chat("")
        self._record_turn_in_tree()


def run_stream_turn(tui: InlineTUI, user_text: str, *, poll_stdin: bool) -> None:
    """Run one interactive assistant/tool turn and record it in tree & session."""
    try:
        prompt_text = expand_skill_command(user_text, tui._skills)
    except SkillError as exc:
        tui._append_chat(tui._c(RED, str(exc)), "")
        return
    _StreamTurnRunner(tui, prompt_text, poll_stdin=poll_stdin).run()
