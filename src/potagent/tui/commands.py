"""Slash-command handlers and option formatting helpers."""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from typing import TYPE_CHECKING

from potagent.agent import read_instructions_file, resolve_project_instructions
from potagent.compaction import extract_compaction_summary
from potagent.config import VALID_THINKING_EFFORTS
from potagent.context_view import format_context_view
from potagent.paths import resolve_paths
from potagent.providers.models import model_vision
from potagent.providers.types import LlamaError, ModelInfo, ThinkingCaps
from potagent.sessions import resolve_session_path
from potagent.tui.completions import (
    SLASH_COMMANDS,
    available_effort_levels,
    parse_index,
    resolve_model_arg,
)
from potagent.tui.overlays import base
from potagent.ui.ansi import (
    CYAN,
    DIM,
    RED,
    RESET,
    YELLOW,
    display_width,
    pad_display,
    truncate_display,
)
from potagent.ui.panels import style_context_lines

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI

# Reads the next key as (kind, value), waiting for one
KeyReader = Callable[[], tuple[str, str]]


def format_bool_opt(value: bool | None, default: bool | None = None) -> str:
    """Format an optional tri-state boolean setting for display."""
    if value is True:
        return "on"
    if value is False:
        return "off"
    if default is not None:
        return f"default ({'on' if default else 'off'})"
    return "default"


def thinking_usage_text(caps: ThinkingCaps) -> str:
    """Build /thinking usage hint tailored to current model capabilities."""
    efforts = available_effort_levels(caps)
    parts = ["on|off|default"]
    if efforts:
        parts.append(f"effort <{'|'.join(efforts)}|default>")
    if caps.supports_preserve_reasoning is not False:
        parts.append("preserve <on|off|default>")
    return f"Usage: /thinking [{' | '.join(parts)}]"


def thinking_caps_lines(caps: ThinkingCaps) -> list[str]:
    """Render server-detected thinking capabilities and defaults as lines."""
    if (
        not caps.known
        and caps.default_enabled is None
        and caps.default_effort is None
        and caps.default_preserve is None
    ):
        return []
    lines: list[str] = []
    if caps.supports_thinking is False:
        t_cap = "no"
    elif caps.supports_thinking is True:
        t_cap = "yes"
    else:
        t_cap = "unknown"
    eff_list = (
        ", ".join(caps.effort_levels)
        if caps.effort_levels
        else ("no" if caps.supports_reasoning_effort is False else "default")
    )
    if caps.supports_preserve_reasoning is True:
        pres_cap = "yes"
    elif caps.supports_preserve_reasoning is False:
        pres_cap = "no"
    else:
        pres_cap = "unknown"
    lines.append(
        f"Model caps: thinking={t_cap} • effort=[{eff_list}] • preserve={pres_cap}"
    )
    if caps.effort_rejected:
        lines.append(f"  rejected effort: {', '.join(caps.effort_rejected)}")
    defs: list[str] = []
    if caps.default_enabled is not None:
        defs.append(f"enabled={'on' if caps.default_enabled else 'off'}")
    if caps.default_effort:
        defs.append(f"effort={caps.default_effort}")
    if caps.default_preserve is not None:
        defs.append(f"preserve={'on' if caps.default_preserve else 'off'}")
    if defs:
        lines.append(f"  server defaults: {' • '.join(defs)}")
    return lines


def _show_context(tui: InlineTUI, title: str, body: str, next_key: KeyReader) -> None:
    """Show a /context view in a panel, coloured like the context boxes in the chat."""
    styled = "\n".join(style_context_lines(body, use_color=tui._use_color))
    base.show_panel(tui, title, styled, next_key)


def _cmd_context(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    arg_clean = arg.strip()
    implicit_sys = tui._implicit_system_prompt()
    if not arg_clean or arg_clean.lower() == "full":
        mode = "full" if arg_clean.lower() == "full" else "overview"
        title_pfx = "Full Context" if mode == "full" else "Context"
        body = format_context_view(
            tui.messages,
            mode=mode,
            n_ctx=tui.n_ctx,
            reported_tokens=tui.last_total_tokens,
            auto_compact=tui.config.auto_compact,
            compact_threshold=tui.config.compact_threshold,
            implicit_system_prompt=implicit_sys,
            tool_schemas=tui._active_tool_schemas(),
        )
        _show_context(tui, f"{title_pfx} ({len(tui.messages)} msgs)", body, next_key)
        return
    if arg_clean.lower() == "summary":
        summary = extract_compaction_summary(tui.messages)
        if summary:
            _show_context(tui, "Compacted Summary", summary, next_key)
        else:
            tui._hint_notice = "No compaction summary in current context."
        return
    idx = parse_index(arg_clean.lstrip("#"))
    if idx is not None:
        try:
            body = format_context_view(
                tui.messages,
                message_index=idx,
                implicit_system_prompt=implicit_sys,
            )
        except IndexError as exc:
            tui._append_chat(tui._c(YELLOW, str(exc)), "")
            return
        _show_context(tui, f"Context Message #{idx}", body, next_key)
        return
    tui._append_chat(tui._c(YELLOW, "Usage: /context [summary|full|#]"), "")


def _require_thinking_supported(tui: InlineTUI, caps: ThinkingCaps) -> bool:
    if caps.supports_thinking is False:
        tui._append_chat(
            tui._c(YELLOW, "Thinking is not supported by the active model."), ""
        )
        return False
    return True


def _show_thinking_status(
    tui: InlineTUI, caps: ThinkingCaps, next_key: KeyReader
) -> None:
    t_state = format_bool_opt(tui.config.thinking_enabled, caps.default_enabled)
    if tui.config.thinking_effort:
        eff = tui.config.thinking_effort
    elif caps.default_effort:
        eff = f"default ({caps.default_effort})"
    else:
        eff = "default"
    pres = format_bool_opt(tui.config.preserve_thinking, caps.default_preserve)
    show = "on" if tui.config.show_reasoning else "off"
    out_lines = [
        f"Thinking: enabled={t_state} • effort={eff} • preserve={pres} • show={show}",
        *thinking_caps_lines(caps),
    ]
    if caps.supports_thinking is not False:
        out_lines.append(tui._c(DIM, thinking_usage_text(caps)))
    base.show_panel(tui, "Thinking", "\n".join(out_lines), next_key)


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
        _show_thinking_status(tui, caps, next_key)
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


def help_table(text_width: int, *, use_color: bool) -> str:
    """
    Every slash command as a row of three aligned columns: the name, the
    arguments and the description, which wraps under itself and ends with
    the command's aliases.
    """
    name_w = max(display_width(cmd.name) for cmd in SLASH_COMMANDS)
    args_w = max(display_width(cmd.args) for cmd in SLASH_COMMANDS)
    # Two spaces between columns
    desc_x = name_w + 2 + args_w + 2
    desc_w = max(20, text_width - desc_x)
    cyan = CYAN if use_color else ""
    dim = DIM if use_color else ""
    rst = RESET if use_color else ""
    rows: list[str] = []
    for cmd in SLASH_COMMANDS:
        desc = cmd.description
        if cmd.aliases:
            desc += f" • also {', '.join(cmd.aliases)}"
        desc_lines = textwrap.wrap(desc, desc_w) or [""]
        name_cell = f"{cyan}{pad_display(cmd.name, name_w)}{rst}"
        args_cell = f"{dim}{pad_display(cmd.args, args_w)}{rst}"
        rows.append(f"{name_cell}  {args_cell}  {desc_lines[0]}".rstrip())
        rows.extend(f"{' ' * desc_x}{line}" for line in desc_lines[1:])
    return "\n".join(rows)


def _cmd_help(tui: InlineTUI, _arg: str, next_key: KeyReader) -> None:
    cols, _ = tui._get_size()
    body = help_table(base.panel_text_width(cols), use_color=tui._use_color)
    base.show_panel(tui, "Commands", body, next_key)


def _cmd_todo(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    if arg.lower() == "clear":
        with tui._render_lock:
            tui._todos.clear()
            tui._tools.clear_todos()
        tui._hint_notice = "Todo list cleared."
        return
    with tui._render_lock:
        todos_snap = list(tui._todos)
    if not todos_snap:
        tui._hint_notice = "No active todo items."
        return
    done_n = sum(1 for t in todos_snap if t.status == "done")
    lines = [
        f"{idx}. [{t.status}] {t.content}" for idx, t in enumerate(todos_snap, start=1)
    ]
    title = f"Todo ({done_n}/{len(todos_snap)} done)"
    base.show_panel(tui, title, "\n".join(lines), next_key)


def _cmd_resume(tui: InlineTUI, arg: str, next_key: KeyReader) -> None:
    if tui._sessions_dir is None:
        tui._append_chat(tui._c(DIM, "Session saving is disabled in this mode."), "")
        return
    if not arg:
        tui._open_session_picker(next_key)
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
        tui._open_tree_picker(next_key)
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


def _cmd_config(tui: InlineTUI, _arg: str, next_key: KeyReader) -> None:
    paths = resolve_paths(workspace=tui.config.workspace)
    t_state = format_bool_opt(tui.config.thinking_enabled)
    user_agents = tui.config.agents_file or paths.agents_file
    active_proj = resolve_project_instructions(
        tui.config.project_agents_file or paths.project_agents_file,
        tui.config.project_claude_file or paths.project_claude_file,
        agents_file=user_agents,
    )
    user_txt = read_instructions_file(user_agents)
    user_display = str(user_agents) if user_txt is not None else "(none)"
    proj_display = str(active_proj[0]) if active_proj is not None else "(none)"
    proj_toml = (
        str(paths.project_config_file)
        if paths.project_config_file.is_file()
        else "(none)"
    )
    eff_str = tui.config.thinking_effort or "default"
    pres_str = format_bool_opt(tui.config.preserve_thinking)
    cfg_lines = [
        f"Config directory: {tui.config.config_dir or paths.config_dir}",
        f"  config.toml:   {paths.config_file}",
        f"  user instr:    {user_display}",
        f"  project .toml: {proj_toml}",
        f"  project instr: {proj_display}",
        f"Settings: tools={'on' if tui._tools_enabled else 'off'} • "
        f"read_only={'on' if tui._read_only else 'off'} • "
        f"thinking={t_state} • effort={eff_str} • preserve={pres_str}",
        f"UI defaults: collapse_thinking={tui.config.collapse_thinking} • "
        f"collapse_tools={tui.config.collapse_tools} • "
        f"show_turn_stats={tui.config.show_turn_stats}",
    ]
    base.show_panel(tui, "Config", "\n".join(cfg_lines), next_key)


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
    cols, _ = tui._get_size()
    if not tui._tools_enabled:
        status = "disabled"
    elif tui._read_only:
        status = "enabled, read-only"
    else:
        status = "enabled"
    lines = [f"Workspace: {tui.config.workspace}"]
    text_w = base.panel_text_width(cols)
    for spec in tui._tools.list_tools():
        short_desc = spec.description.split(". ", 1)[0].rstrip(".")
        # One row per tool: "• name [risk]: " takes seven cells besides the
        # name and the risk.
        max_desc = max(20, text_w - len(spec.name) - len(spec.risk) - 7)
        lines.append(
            f"• {spec.name} [{spec.risk}]: {truncate_display(short_desc, max_desc)}"
        )
    base.show_panel(tui, f"Agent tools ({status})", "\n".join(lines), next_key)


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


def _cmd_props(tui: InlineTUI, _arg: str, next_key: KeyReader) -> None:
    if tui.server.mode == "router" and not tui.active_model:
        tui._append_chat(
            tui._c(DIM, "No model selected. Use /model to pick one first."), ""
        )
        return
    try:
        model_id = tui.active_model
        router_mode = tui.server.mode == "router"
        props = tui._server_call(
            lambda: tui.client.get_model_props(
                model_id, router_mode=router_mode, autoload=False
            ),
            note="Fetching model properties...",
        )
    except LlamaError as exc:
        tui._append_chat(tui._c(RED, f"[error] {exc}"), "")
        return
    tui.n_ctx = props.n_ctx or tui.n_ctx
    tui.thinking_caps = tui._merge_caps_for_model(props.thinking_caps, tui.active_model)
    tui.vision = model_vision(props, tui._model_info(tui.active_model))
    lines = [f"Model: {props.model_id or '(unknown)'}"]
    if props.n_ctx is not None:
        lines.append(f"  n_ctx: {props.n_ctx:,}")
    if props.total_slots is not None:
        lines.append(f"  total_slots: {props.total_slots}")
    if props.model_path:
        lines.append(f"  model_path: {props.model_path}")
    if tui.vision is not None:
        lines.append(f"  vision: {'yes' if tui.vision else 'no'}")
    for cap_ln in thinking_caps_lines(tui.thinking_caps):
        lines.append(f"  {cap_ln.strip()}")
    base.show_panel(tui, "Model properties", "\n".join(lines), next_key)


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
        tui._open_model_picker(next_key)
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
    "/help": _cmd_help,
    "/todo": _cmd_todo,
    "/thinking": _cmd_thinking,
    "/think": _cmd_thinking,
    "/config": _cmd_config,
    "/tools": _cmd_tools,
    "/readonly": _cmd_readonly,
    "/read-only": _cmd_readonly,
    "/props": _cmd_props,
    "/unload": _cmd_unload,
    "/resume": _cmd_resume,
    "/sessions": _cmd_resume,
    "/tree": _cmd_tree,
    "/model": _cmd_model,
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
