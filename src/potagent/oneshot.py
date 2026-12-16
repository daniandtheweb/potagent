"""Non-interactive one-shot (`-p` / `--prompt`) turn runner."""

from __future__ import annotations

import copy
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from potagent.agent import (
    AgentStepStart,
    AgentTurnDone,
    ContextCompacted,
    StepStreamFinished,
    TodoUpdated,
    ToolCallFinished,
    ToolCallStarted,
    close_dangling_tool_calls,
    run_agent_turn,
)
from potagent.config import Config
from potagent.images import ImageAttachment, build_user_content, next_image_number
from potagent.providers.events import (
    ReasoningDelta,
    TextDelta,
    UsageStats,
)
from potagent.providers.llamacpp.client import LlamaClient, fetch_model_props
from potagent.providers.llamacpp.thinking import (
    build_thinking_extra_body,
    merge_thinking_defaults,
    resolve_effective_preserve,
)
from potagent.providers.models import model_vision, select_initial_model
from potagent.providers.types import (
    LlamaError,
    ModelInfo,
    ServerInfo,
    ThinkingCaps,
)
from potagent.sessions import LoadedSession, SessionRecorder, TurnProgress
from potagent.skills import (
    SkillError,
    SkillScan,
    collapse_skill_block,
    expand_skill_command,
    load_skills,
    skill_dirs,
)
from potagent.tools.formatting import format_tool_args_lines
from potagent.tools.registry import build_default_registry
from potagent.tree import ChatEntry, ConversationTree, TreeNode, summarize_turn
from potagent.ui.ansi import format_elapsed


@dataclass
class SessionState:
    """Mutable state for an interactive or one-shot Potagent session."""

    client: LlamaClient
    config: Config
    server: ServerInfo
    models: list[ModelInfo]
    active_model: str | None
    n_ctx: int | None
    messages: list[dict[str, Any]]
    thinking_caps: ThinkingCaps = field(default_factory=ThinkingCaps)
    # Whether the active model takes images; None when the server does not say
    vision: bool | None = None
    session: SessionRecorder | None = None
    tree: ConversationTree | None = None
    skills: SkillScan = field(default_factory=SkillScan)


def _format_usage_line(
    usage: UsageStats | None,
    n_ctx: int | None,
    *,
    elapsed: float | None = None,
) -> str:
    parts: list[str] = []
    if usage is not None:
        if usage.total_tokens:
            if n_ctx:
                ctx_part = f"{usage.total_tokens:,} / {n_ctx:,} ctx"
            else:
                ctx_part = f"{usage.total_tokens:,} tok"
            parts.append(ctx_part)
        if usage.cached_tokens:
            parts.append(f"cached {usage.cached_tokens:,}")
        if usage.prompt_per_second:
            parts.append(f"pp {usage.prompt_per_second:.1f} tok/s")
        if usage.predicted_per_second:
            parts.append(f"tg {usage.predicted_per_second:.1f} tok/s")
    if elapsed is not None:
        parts.append(format_elapsed(elapsed))
    if not parts:
        return ""
    return f"[{' | '.join(parts)}]"


def _attach_images(
    messages: list[dict[str, Any]],
    user_text: str,
    images: Sequence[ImageAttachment],
) -> tuple[str, str | list[dict[str, Any]]]:
    """Add images to a prompt: (text to show, user message content).

    The images follow the prompt on a line of their own, each behind its
    "[Image #n]" label, numbered on from those already in the conversation.
    """
    first = next_image_number(messages)
    numbered = dict(enumerate(images, start=first))
    parts: list[str | int] = [f"{user_text}\n" if user_text and numbered else user_text]
    for number in numbered:
        if number != first:
            parts.append(" ")
        parts.append(number)
    return build_user_content(parts, numbered)


class _TurnRunner:
    """Executes one streaming user turn, formatting output and recording history."""

    def __init__(
        self,
        state: SessionState,
        user_text: str,
        images: Sequence[ImageAttachment] = (),
    ) -> None:
        self.state = state
        shown, self.user_content = _attach_images(state.messages, user_text, images)
        # A /skill:name prompt sends the skill's instructions but shows only
        # the command
        self.user_text = collapse_skill_block(shown)
        self.turn_start = time.monotonic()
        self.msg_start_len = len(state.messages)
        self.is_tty = sys.stdout.isatty()
        self.dim_start = "\033[2m" if self.is_tty else ""
        self.dim_end = "\033[0m" if self.is_tty else ""
        self.in_reasoning = False
        self.wrote_text = False
        self.usage: UsageStats | None = None
        self.interrupted = False
        self.compacted_in_turn = False
        self.turn_tool_count = 0
        self.tool_starts: dict[str, float] = {}
        self.last_assistant_text = ""
        self.reasoning_parts: list[str] = []
        self.text_parts: list[str] = []
        # The prompt's tree node, added when it is sent, and its reply's ID
        self.user_node: TreeNode | None = None
        self.reply_id = 0
        self.last_save = 0.0
        self.save_warned = False
        self.cur_node = (
            state.tree.get(state.tree.current_id) if state.tree is not None else None
        )
        self.next_eid = self.cur_node.next_entry_id if self.cur_node is not None else 1
        self.entries_delta: list[ChatEntry] = [
            ChatEntry(kind="user", text=self.user_text),
            ChatEntry(kind="normal", text=""),
        ]

    def _close_reasoning(self, suffix: str = "\n") -> None:
        if self.in_reasoning:
            sys.stdout.write(f"{self.dim_end}{suffix}")
            self.in_reasoning = False

    def _close_stream(self, *, text_suffix: str = "\n") -> None:
        if self.in_reasoning:
            self._close_reasoning("\n")
        elif self.wrote_text and text_suffix:
            sys.stdout.write(text_suffix)
            self.wrote_text = False

    def _handle_event(self, event: Any) -> None:
        match event:
            case AgentStepStart():
                self.in_reasoning = False
                self.wrote_text = False
                self.reasoning_parts.clear()
                self.text_parts.clear()
            case ReasoningDelta():
                self._on_reasoning_delta(event)
            case TextDelta():
                self._on_text_delta(event)
            case StepStreamFinished():
                self._on_step_finished(event)
            case ToolCallStarted():
                self._on_tool_started(event)
            case ToolCallFinished():
                self._on_tool_finished(event)
            case TodoUpdated():
                self._on_todo_updated(event)
            case ContextCompacted():
                self._on_compacted(event)
            case AgentTurnDone():
                self.usage = event.usage
                if event.finish_reason == "cancelled":
                    self.interrupted = True

    def _on_reasoning_delta(self, event: ReasoningDelta) -> None:
        if not self.state.config.show_reasoning:
            return
        self.reasoning_parts.append(event.text)
        if not self.in_reasoning:
            prefix = (
                f"{self.dim_start}[thinking] " if not self.is_tty else self.dim_start
            )
            sys.stdout.write(prefix)
            self.in_reasoning = True
        sys.stdout.write(event.text)
        sys.stdout.flush()

    def _on_text_delta(self, event: TextDelta) -> None:
        self._close_reasoning("\n\n")
        self.text_parts.append(event.text)
        sys.stdout.write(event.text)
        sys.stdout.flush()
        self.wrote_text = True

    def _on_step_finished(self, event: StepStreamFinished) -> None:
        r_txt = "".join(self.reasoning_parts)
        self.reasoning_parts.clear()
        self.text_parts.clear()
        if r_txt:
            self.entries_delta.append(
                ChatEntry(
                    kind="thinking",
                    text=r_txt,
                    entry_id=self.next_eid,
                    collapsed=self.state.config.collapse_thinking,
                )
            )
            self.next_eid += 1
            if event.text or event.tool_calls:
                self.entries_delta.append(ChatEntry(kind="normal", text=""))
        if event.text:
            self.last_assistant_text = event.text
            self.entries_delta.append(
                ChatEntry(
                    kind="assistant",
                    text=event.text,
                    entry_id=self.next_eid,
                )
            )
            self.next_eid += 1

    def _on_tool_started(self, event: ToolCallStarted) -> None:
        self.turn_tool_count += 1
        self.tool_starts[event.call.id] = time.monotonic()
        self._close_stream()
        print(f"[tool] {event.call.name}")
        for arg_ln in format_tool_args_lines(event.call.arguments_raw):
            print(f"  {arg_ln}")

    def _on_tool_finished(self, event: ToolCallFinished) -> None:
        t_el = max(
            0.0,
            time.monotonic() - self.tool_starts.pop(event.call.id, self.turn_start),
        )
        self.entries_delta.append(
            ChatEntry(
                kind="tool",
                text="",
                entry_id=self.next_eid,
                collapsed=self.state.config.collapse_tools,
                tool_name=event.call.name,
                tool_args=event.call.arguments_raw,
                tool_output=event.output,
                tool_status="error" if event.is_error else "ok",
                tool_elapsed=t_el,
            )
        )
        self.next_eid += 1
        tag = "error" if event.is_error else "ok"
        print(f"  [{tag}]")
        out_lines = event.output.splitlines() if event.output else ["(no output)"]
        for out_ln in out_lines:
            print(f"  {out_ln}")

    def _on_todo_updated(self, event: TodoUpdated) -> None:
        if not event.todos:
            return
        done_n = sum(1 for t in event.todos if t.status == "done")
        cur_t = next(
            (t.content for t in event.todos if t.status == "in_progress"),
            None,
        )
        cur_txt = f" ({cur_t})" if cur_t else ""
        print(f"[todo] {done_n}/{len(event.todos)} done{cur_txt}")

    def _on_compacted(self, event: ContextCompacted) -> None:
        self.compacted_in_turn = True
        self._close_stream()
        msg_line = (
            f"[auto-compacted ({event.stage}): "
            f"{event.tokens_before:,} -> {event.tokens_after:,} tokens]"
        )
        print(msg_line)
        self.entries_delta.append(ChatEntry(kind="normal", text=msg_line))

    def _rollback_unanswered_user_message(self) -> None:
        if (
            not self.compacted_in_turn
            and len(self.state.messages) == self.msg_start_len + 1
        ):
            self.state.messages.pop()

    def _refresh_router_model_props(self) -> None:
        # Router mode may autoload the model on its first turn while state.models
        # still reports status="unloaded" from startup, so query /props directly.
        if not (
            self.state.server.mode == "router"
            and (self.state.n_ctx is None or not self.state.thinking_caps.known)
            and self.state.active_model
        ):
            return
        try:
            props = self.state.client.get_model_props(
                self.state.active_model,
                router_mode=True,
                autoload=False,
            )
            if props.n_ctx:
                self.state.n_ctx = props.n_ctx
            model_info = next(
                (m for m in self.state.models if m.id == self.state.active_model),
                None,
            )
            self.state.thinking_caps = merge_thinking_defaults(
                props.thinking_caps, model_info
            )
            self.state.vision = model_vision(props, model_info)
        except LlamaError:
            pass

    def _print_usage_stats(self) -> None:
        elapsed = max(0.0, time.monotonic() - self.turn_start)
        stats = _format_usage_line(self.usage, self.state.n_ctx, elapsed=elapsed)
        if stats:
            if self.is_tty:
                print(f"\033[2m{stats}\033[0m")
            else:
                print(stats)
            self.entries_delta.append(ChatEntry(kind="normal", text=stats))
        self.entries_delta.append(ChatEntry(kind="normal", text=""))

    def _begin_turn(self) -> None:
        if self.state.tree is None:
            return
        self.user_node, self.reply_id = self.state.tree.begin_turn(
            user_text=self.user_text, model=self.state.active_model
        )
        self._save_progress()

    def _save_progress(self) -> None:
        """Back up the turn so far, with the step being streamed, to disk."""
        session = self.state.session
        if session is None or self.user_node is None:
            return
        self.last_save = time.monotonic()
        messages = self.state.messages
        progress = TurnProgress(
            user_node=self.user_node,
            reply_id=self.reply_id,
            messages_delta=messages[self.msg_start_len :],
            chat_entries_delta=list(self.entries_delta),
            next_entry_id=self.next_eid,
            last_text=self.last_assistant_text,
            partial_reasoning="".join(self.reasoning_parts),
            partial_text="".join(self.text_parts),
            thinking_collapsed=self.state.config.collapse_thinking,
            total_tokens=self.usage.total_tokens if self.usage is not None else 0,
            model=self.state.active_model,
            tool_count=self.turn_tool_count,
            messages_snapshot=list(messages) if self.compacted_in_turn else None,
        )
        try:
            session.save_progress(progress)
        except (OSError, ValueError) as exc:
            # One warning per turn; the next backup may still succeed.
            if not self.save_warned:
                self.save_warned = True
                print(f"Warning: could not save session: {exc}", file=sys.stderr)

    def _maybe_save_progress(self) -> None:
        interval = self.state.config.checkpoint_interval
        if interval > 0 and time.monotonic() - self.last_save >= interval:
            self._save_progress()

    def _record_turn(self, suffix: str = "") -> None:
        if self.state.tree is None or self.user_node is None:
            return
        prev_entries = self.cur_node.chat_entries if self.cur_node is not None else []
        summary = summarize_turn(self.last_assistant_text, self.turn_tool_count)
        summary = f"{summary}{suffix}"
        assistant_node = self.state.tree.finish_turn(
            self.user_node,
            self.reply_id,
            assistant_summary=summary,
            messages=self.state.messages,
            chat_entries=[*prev_entries, *self.entries_delta],
            next_entry_id=self.next_eid,
            total_tokens=(self.usage.total_tokens if self.usage is not None else 0),
            model=self.state.active_model,
            tool_count=self.turn_tool_count,
        )
        if self.state.session is not None:
            try:
                self.state.session.append_turn(
                    self.user_node,
                    assistant_node,
                    messages_delta=self.state.messages[self.msg_start_len :],
                    chat_entries_delta=self.entries_delta,
                    messages_snapshot=(
                        self.state.messages if self.compacted_in_turn else None
                    ),
                )
            except (OSError, ValueError) as exc:
                print(
                    f"Warning: could not save session: {exc}",
                    file=sys.stderr,
                )

    def run(self) -> bool:
        """Execute the turn and return True unless interrupted or failed."""
        state = self.state
        state.messages.append({"role": "user", "content": self.user_content})
        self._begin_turn()
        registry = (
            build_default_registry(
                state.config.workspace,
                enable_web=state.config.enable_web,
                read_only=state.config.read_only,
            )
            if state.config.enable_tools
            else None
        )

        try:
            for event in run_agent_turn(
                state.client,
                state.messages,
                model=state.active_model,
                registry=registry,
                workspace=state.config.workspace,
                temperature=state.config.temperature,
                max_tokens=state.config.max_tokens,
                agents_file=state.config.agents_file,
                project_agents_file=state.config.project_agents_file,
                project_claude_file=state.config.project_claude_file,
                extra_body=build_thinking_extra_body(
                    state.config, caps=state.thinking_caps
                ),
                preserve_thinking=resolve_effective_preserve(
                    state.config, state.thinking_caps
                ),
                n_ctx=state.n_ctx,
                auto_compact=state.config.auto_compact,
                compact_threshold=state.config.compact_threshold,
                vision=state.vision,
                skills=state.skills.skills,
            ):
                self._handle_event(event)
                if isinstance(event, ToolCallStarted):
                    # A tool can run for long without events: save before it.
                    self._save_progress()
                else:
                    self._maybe_save_progress()
        except KeyboardInterrupt:
            self.interrupted = True
            close_dangling_tool_calls(state.messages)
            self._close_reasoning("")
            sys.stdout.write("\n[interrupted]\n")
            sys.stdout.flush()
        except LlamaError as exc:
            self._close_reasoning("")
            sys.stdout.write(f"\n[error] {exc}\n")
            sys.stdout.flush()
            self._rollback_unanswered_user_message()
            # Kept even with no reply: the prompt was saved when it was sent.
            self._record_turn(" [error]")
            return False

        self._close_stream(text_suffix="" if self.interrupted else "\n")
        if self.interrupted:
            self._rollback_unanswered_user_message()

        self._refresh_router_model_props()
        self._print_usage_stats()
        self._record_turn(" [interrupted]" if self.interrupted else "")
        return not self.interrupted


def run_turn(
    state: SessionState,
    user_text: str,
    images: Sequence[ImageAttachment] = (),
) -> bool:
    """Send a user turn, run agent tool calls if any, and save history."""
    try:
        prompt_text = expand_skill_command(user_text, state.skills)
    except SkillError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return False
    return _TurnRunner(state, prompt_text, images).run()


def connect_and_init(
    cfg: Config,
    *,
    initial_session: LoadedSession | None = None,
) -> SessionState:
    """Connect to llama-server, detect model capabilities, and initialize state."""
    client = LlamaClient(cfg.server_url, api_key=cfg.api_key, timeout=cfg.timeout)
    server = client.detect_server()
    models = client.list_models()
    active_model = select_initial_model(server, models, cfg.model)
    props = fetch_model_props(client, server, active_model, models)
    n_ctx = props.n_ctx if props is not None else None
    thinking_caps = props.thinking_caps if props is not None else ThinkingCaps()
    vision = props.vision if props is not None else None
    skills = load_skills(skill_dirs(cfg.workspace, cfg.user_skills_dir))
    for warning in skills.warnings:
        print(f"Warning: skill {warning}", file=sys.stderr)
    if initial_session is not None:
        tree = initial_session.tree
        cur = tree.get(tree.current_id) or tree.nodes[0]
        messages = copy.deepcopy(cur.messages)
        session = (
            SessionRecorder.from_loaded(initial_session, sessions_dir=cfg.sessions_dir)
            if cfg.sessions_dir is not None
            else None
        )
    else:
        messages = []
        if cfg.system_prompt:
            messages.append({"role": "system", "content": cfg.system_prompt})
        tree = ConversationTree(system_messages=messages)
        session = (
            SessionRecorder(
                sessions_dir=cfg.sessions_dir,
                workspace=cfg.workspace,
                system_messages=messages,
            )
            if cfg.sessions_dir is not None
            else None
        )
    return SessionState(
        client=client,
        config=cfg,
        server=server,
        models=models,
        active_model=active_model,
        n_ctx=n_ctx,
        messages=messages,
        thinking_caps=thinking_caps,
        vision=vision,
        session=session,
        tree=tree,
        skills=skills,
    )
