"""
Slash commands: reading their arguments, changing settings, and opening
the overlays in tui/overlays/ that show information.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from potagent.config import VALID_THINKING_EFFORTS
from potagent.providers.types import LlamaError, ModelInfo, ThinkingCaps
from potagent.sessions import resolve_session_path
from potagent.tui.completions import (
    available_effort_levels,
    parse_index,
    resolve_model_arg,
)
from potagent.tui.overlays.base import KeyReader
from potagent.tui.overlays.config import show_config
from potagent.tui.overlays.context import show_context, show_message, show_summary
from potagent.tui.overlays.help import show_help
from potagent.tui.overlays.model_picker import open_model_picker
from potagent.tui.overlays.props import show_props
from potagent.tui.overlays.session_picker import open_session_picker
from potagent.tui.overlays.thinking import show_thinking, thinking_usage_text
from potagent.tui.overlays.todo import show_todo
from potagent.tui.overlays.tools import show_tools
from potagent.tui.overlays.tree_picker import open_tree_picker
from potagent.ui.ansi import DIM, RED, YELLOW

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def _cmd_context(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    sub = arg.strip().lower()
    if sub in ("", "full"):
        show_context(tui, sub == "full", next_key)
        return
    if sub == "summary":
        show_summary(tui, next_key)
        return
    idx = parse_index(sub.lstrip("#"))
    if idx is not None:
        show_message(tui, idx, next_key)
        return
    tui._append_chat(tui._c(YELLOW, "Usage: /context [summary|full|#]"), "")


def _require_thinking_supported(tui: InlineTUI, caps: ThinkingCaps) -> bool:
    if caps.supports_thinking is False:
        tui._append_chat(
            tui._c(YELLOW, "Thinking is not supported by the active model."), ""
        )
        return False
    return True


def _set_thinking_preserve(tui: InlineTUI, caps: ThinkingCaps, val: str) -> bool:
    if val in ("default", "none", "unset"):
        tui.config.preserve_thinking = None
        tui._hint_notice = "Preserve thinking reset to server default."
        return True
    if val in ("on", "true", "1", "yes"):
        if not _require_thinking_supported(tui, caps):
            return True
        if caps.supports_preserve_reasoning is False:
            tui._append_chat(
                tui._c(
                    YELLOW,
                    "Preserve thinking is not supported by the active model.",
                ),
                "",
            )
            return True
        tui.config.preserve_thinking = True
        tui._hint_notice = "Preserve thinking enabled."
        return True
    if val in ("off", "false", "0", "no"):
        tui.config.preserve_thinking = False
        tui._hint_notice = "Preserve thinking disabled."
        return True
    return False


def _set_thinking_effort(
    tui: InlineTUI,
    caps: ThinkingCaps,
    efforts: list[str],
    sub: str,
    toks: list[str],
) -> bool:
    eff_arg = toks[1] if sub == "effort" and len(toks) == 2 else sub
    if (
        sub == "effort"
        and len(toks) == 2
        and eff_arg
        in (
            "default",
            "none",
            "unset",
        )
    ):
        tui.config.thinking_effort = None
        tui._hint_notice = "Thinking effort reset to default."
        return True
    valid_shape = (sub != "effort" and len(toks) == 1) or (
        sub == "effort" and len(toks) == 2
    )
    if not valid_shape:
        return False
    if not _require_thinking_supported(tui, caps):
        return True
    if eff_arg in efforts:
        tui.config.thinking_effort = eff_arg
        tui._hint_notice = f"Thinking effort set to {eff_arg}."
        return True
    if sub == "effort" or eff_arg in VALID_THINKING_EFFORTS:
        if not efforts:
            msg = "Reasoning effort levels are not supported by the active model."
        else:
            msg = (
                f"Unsupported effort {eff_arg!r}; "
                f"supported for this model: {', '.join(efforts)}."
            )
        tui._append_chat(tui._c(YELLOW, msg), "")
        return True
    return False


def _cmd_thinking(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    caps = tui.thinking_caps
    if not arg:
        show_thinking(tui, next_key)
        return

    toks = arg.lower().split()
    sub = toks[0]
    if sub in ("on", "enable", "true"):
        if _require_thinking_supported(tui, caps):
            tui.config.thinking_enabled = True
            tui._hint_notice = "Thinking enabled."
        return
    if sub in ("off", "disable", "false"):
        if _require_thinking_supported(tui, caps):
            tui.config.thinking_enabled = False
            tui._hint_notice = "Thinking disabled."
        return
    if sub == "default":
        tui.config.thinking_enabled = None
        tui.config.thinking_effort = None
        tui.config.preserve_thinking = None
        tui._hint_notice = "Thinking reset to server defaults."
        return
    if (
        sub == "preserve"
        and len(toks) == 2
        and _set_thinking_preserve(tui, caps, toks[1])
    ):
        return
    efforts = available_effort_levels(caps)
    if _set_thinking_effort(tui, caps, efforts, sub, toks):
        return
    tui._append_chat(tui._c(YELLOW, thinking_usage_text(caps)), "")


def _cmd_todo(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    if arg.lower() != "clear":
        show_todo(tui, next_key)
        return
    with tui._render_lock:
        tui._todos.clear()
        tui._tools.clear_todos()
    tui._hint_notice = "Todo list cleared."


def _cmd_resume(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    if tui._sessions_dir is None:
        tui._append_chat(tui._c(DIM, "Session saving is disabled in this mode."), "")
        return
    if not arg:
        open_session_picker(tui, next_key)
        return
    try:
        target_path = resolve_session_path(
            tui._sessions_dir, arg, workspace=tui.config.workspace
        )
    except (FileNotFoundError, ValueError) as exc:
        tui._append_chat(tui._c(YELLOW, str(exc)), "")
        return
    tui._resume_session_path(target_path)


def _cmd_tree(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    if not tui._tree.has_history():
        tui._append_chat(
            tui._c(
                DIM,
                "No conversation history yet. Send a message to start the tree.",
            ),
            "",
        )
        return
    if not arg:
        open_tree_picker(tui, next_key)
        return
    raw_id = arg.lstrip("#").strip()
    parsed_id = parse_index(raw_id)
    node_id = parsed_id if parsed_id is not None else -1
    if tui._tree.get(node_id) is None:
        tui._append_chat(
            tui._c(YELLOW, f"Unknown tree node {arg!r}. Use /tree to browse."),
            "",
        )
        return
    tui._navigate_to_tree_node(node_id)


def _cmd_tools(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    sub = arg.lower()
    if sub in ("on", "enable", "true"):
        tui._tools_enabled = True
        tui._hint_notice = "Agent tools enabled."
        return
    if sub in ("off", "disable", "false"):
        tui._tools_enabled = False
        tui._hint_notice = "Agent tools disabled (chat-only mode)."
        return
    show_tools(tui, next_key)


def _cmd_readonly(tui: InlineTUI, arg: str, _next_key: KeyReader) -> None:
    sub = arg.lower()
    if not sub:
        tui._read_only = not tui._read_only
    elif sub in ("on", "enable", "true", "1"):
        tui._read_only = True
    elif sub in ("off", "disable", "false", "0"):
        tui._read_only = False
    else:
        tui._append_chat(tui._c(YELLOW, "Usage: /readonly [on|off]"), "")
        return

    if tui._read_only:
        tui._hint_notice = "Read-only mode enabled (file writes and shell disabled)."
    else:
        tui._hint_notice = "Read-only mode disabled (all tools available)."


def _cmd_unload(tui: InlineTUI, arg: str, _next_key: KeyReader) -> None:
    if tui.server.mode != "router":
        tui._append_chat(tui._c(DIM, "/unload is only available in router mode."), "")
        return
    if not arg:
        tui._append_chat(tui._c(DIM, "Usage: /unload <model_id|#>"), "")
        return
    target = resolve_model_arg(arg, tui.models)
    if not target:
        tui._append_chat(tui._c(YELLOW, f"Unknown model {arg!r}."), "")
        return
    try:

        def _unload_and_list() -> list[ModelInfo]:
            tui.client.unload_model(target)
            return tui.client.list_models()

        tui.models = tui._server_call(_unload_and_list, note=f"Unloading {target}...")
        tui._hint_notice = f"Unloaded {target}."
    except LlamaError as exc:
        tui._append_chat(tui._c(RED, f"[error] {exc}"), "")


def _cmd_reload(tui: InlineTUI, _arg: str, _next_key: KeyReader) -> None:
    tui._skills = tui._scan_skills()
    count = len(tui._skills.skills)
    tui._append_chat(tui._c(DIM, f"Reloaded {count} skill{'' if count == 1 else 's'}."))
    tui._show_skill_warnings()
    if not tui._skills.warnings:
        tui._append_chat("")


def _cmd_model(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    if tui.server.mode != "router":
        ctx = f" (ctx {tui.n_ctx:,})" if tui.n_ctx else ""
        tui._append_chat(
            tui._c(
                DIM,
                f"Single-server mode: {tui.active_model or '(default)'}{ctx}. "
                "Switching requires router mode.",
            ),
            "",
        )
        return
    if not arg:
        open_model_picker(tui, next_key)
        return
    try:
        tui.models = tui._server_call(tui.client.list_models, note="Fetching models...")
    except LlamaError as exc:
        tui._append_chat(tui._c(RED, f"[error] {exc}"), "")
        return
    target = resolve_model_arg(arg, tui.models)
    if not target or target not in {m.id for m in tui.models}:
        msg = f"Unknown model {arg!r}. Use /model to pick interactively."
        tui._append_chat(tui._c(YELLOW, msg), "")
        return
    tui._switch_and_load_model(target)


# Every handler gets the key reader, so a command can open a picker or a
# panel that reads keys until it closes.
_COMMANDS: dict[str, Callable[[InlineTUI, str, KeyReader], None]] = {
    "/clear": lambda tui, _arg, _next_key: tui._start_new_session(),
    "/new": lambda tui, _arg, _next_key: tui._start_new_session(),
    "/context": _cmd_context,
    "/help": lambda tui, _arg, next_key: show_help(tui, next_key),
    "/todo": _cmd_todo,
    "/thinking": _cmd_thinking,
    "/think": _cmd_thinking,
    "/config": lambda tui, _arg, next_key: show_config(tui, next_key),
    "/tools": _cmd_tools,
    "/readonly": _cmd_readonly,
    "/read-only": _cmd_readonly,
    "/props": lambda tui, _arg, next_key: show_props(tui, next_key),
    "/unload": _cmd_unload,
    "/resume": _cmd_resume,
    "/sessions": _cmd_resume,
    "/tree": _cmd_tree,
    "/model": _cmd_model,
    "/reload": _cmd_reload,
}


def handle_slash(
    tui: InlineTUI,
    line: str,
    next_key: KeyReader,
    *,
    poll_stdin: bool = False,
) -> bool:
    """Execute a slash command; return False to exit the TUI loop."""
    parts = line.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/compact":
        tui._run_compact(focus=arg, poll_stdin=poll_stdin)
        return True
    if (handler := _COMMANDS.get(cmd)) is not None:
        handler(tui, arg, next_key)
        return True

    tui._append_chat(tui._c(DIM, f"Unknown command {cmd!r}. Type /help."), "")
    return True
