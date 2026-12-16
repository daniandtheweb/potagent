"""Slash-command registry, argument helpers, and interactive autocompletion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from potagent.config import VALID_THINKING_EFFORTS
from potagent.providers.models import sort_models
from potagent.providers.types import ModelInfo, ThinkingCaps
from potagent.sessions import SessionSummary, format_relative_time
from potagent.skills import SKILL_COMMAND, Skill, is_skill_command
from potagent.tree import ConversationTree
from potagent.ui.ansi import truncate_display
from potagent.ui.footer import CompletionItem
from potagent.ui.pickers import tree_node_icon


def awaits_argument(text: str) -> bool:
    """Whether the prompt holds a command and a space, with no argument yet."""
    if not text.startswith("/") or "\n" in text or " " not in text:
        return False
    return not text.split(" ", 1)[1].strip()


@dataclass
class CompletionMenu:
    """The slash-command menu's highlight, for the prompt text it was made for.

    New prompt text starts the menu afresh, shown again after Esc hid it.
    The first item is highlighted, except after a command and a space: the
    menu then lists the arguments with none highlighted, so Enter runs the
    command bare, until an argument is typed or Up/Down picks one.
    """

    index: int = 0
    dismissed: bool = False
    _text: str = ""

    def follow(self, text: str) -> None:
        """Start afresh if the prompt text changed since the last call."""
        if text != self._text:
            self.index = -1 if awaits_argument(text) else 0
            self.dismissed = False
            self._text = text

    def move(self, step: int, count: int) -> None:
        if self.index < 0:
            self.index = 0 if step > 0 else count - 1
            return
        self.index = (self.index + step) % count

    def selected(self, items: list[CompletionItem]) -> int | None:
        """Where the highlight is in items, or None when nothing is.

        The list can shrink under a highlight that stays put, as when the
        sessions are listed again.
        """
        if self.index < 0 or not items:
            return None
        return min(self.index, len(items) - 1)


@dataclass(frozen=True, slots=True)
class SlashCommand:
    """Slash command definition for help and autocompletion preview."""

    name: str
    args: str
    description: str
    # Other names that run the same command, shown in /help but not completed
    aliases: tuple[str, ...] = ()


SLASH_COMMANDS: tuple[SlashCommand, ...] = (
    SlashCommand("/model", "[id|#]", "Select and load a model (router mode)"),
    SlashCommand("/unload", "<id|#>", "Unload a model from the router"),
    SlashCommand("/tools", "[on|off]", "List available agent tools or toggle tool use"),
    SlashCommand(
        "/readonly",
        "[on|off]",
        "Toggle read-only mode (disable file writes and shell)",
        aliases=("/read-only",),
    ),
    SlashCommand(
        "/thinking",
        "[on|off|effort|preserve]",
        "View or change thinking mode, effort, and preservation",
        aliases=("/think",),
    ),
    SlashCommand("/config", "", "Show active config paths and settings"),
    SlashCommand("/props", "", "Show active model context and slot properties"),
    SlashCommand("/tree", "[id]", "Browse or jump to a previous conversation state"),
    SlashCommand(
        "/resume",
        "[id]",
        "Browse or resume a saved chat session",
        aliases=("/sessions",),
    ),
    SlashCommand(
        "/clear",
        "",
        "Start a new session with empty context; the old one stays in /resume",
    ),
    SlashCommand("/new", "", "Alias of /clear"),
    SlashCommand("/todo", "[clear]", "Show or clear the active task todo list"),
    SlashCommand(
        SKILL_COMMAND,
        "<name> [request]",
        "Send a skill's instructions, with an optional request",
    ),
    SlashCommand("/reload", "", "Scan the skill folders again"),
    SlashCommand("/compact", "[focus]", "Compact conversation history into a summary"),
    SlashCommand(
        "/context",
        "[summary|full|#]",
        "Inspect messages and summary currently in context",
    ),
    SlashCommand("/help", "", "Show available commands"),
    SlashCommand("/exit", "", "Exit Potagent", aliases=("/quit",)),
)


def parse_index(raw: str) -> int | None:
    """Parse a non-negative integer argument, or None if it is not one.

    str.isdigit() also accepts characters such as "²" that int() rejects,
    and int() refuses very long digit strings, so both are guarded here.
    """
    if not raw.isdecimal() or len(raw) > 18:
        return None
    return int(raw)


def resolve_model_arg(arg: str, models: list[ModelInfo]) -> str | None:
    """Resolve a model ID or 1-based sorted index."""
    ordered = sort_models(models)
    idx = parse_index(arg)
    if idx is not None:
        if 1 <= idx <= len(ordered):
            return ordered[idx - 1].id
        return None
    for m in ordered:
        if m.id == arg:
            return m.id
    return arg or None


def available_effort_levels(caps: ThinkingCaps | None) -> tuple[str, ...]:
    """Return supported reasoning effort levels for the active model."""
    if caps is not None and (
        caps.supports_thinking is False or caps.supports_reasoning_effort is False
    ):
        return ()
    if caps is not None and caps.effort_levels:
        return caps.effort_levels
    return tuple(
        lvl
        for lvl in VALID_THINKING_EFFORTS
        if caps is None or lvl not in caps.effort_rejected
    )


def argument_hint(text: str) -> str:
    """The arguments of the command in text, such as "[id|#]", or ""."""
    name = text.split(" ", 1)[0].lower()
    if is_skill_command(name):
        return "[request]"
    for cmd in SLASH_COMMANDS:
        if name == cmd.name or name in cmd.aliases:
            return cmd.args
    return ""


def accepted_text(item: CompletionItem) -> str:
    """The prompt text Tab puts in for a completion.

    A command name that takes arguments gets a trailing space, so the menu
    goes on to show them.
    """
    text = item.insert_text
    # "/skill:" goes on to the skill names; a skill name to its request
    if " " in text or text == SKILL_COMMAND:
        return text
    if is_skill_command(text):
        return f"{text} "
    for cmd in SLASH_COMMANDS:
        if cmd.name == text and cmd.args:
            return f"{text} "
    return text


def _thinking_command_preview(caps: ThinkingCaps) -> tuple[str, str]:
    if caps.supports_thinking is False:
        return "/thinking", "Not supported by active model"
    parts = ["on", "off"]
    efforts = available_effort_levels(caps)
    if efforts:
        parts.append(f"effort <{'|'.join(efforts)}>")
    if caps.supports_preserve_reasoning is not False:
        parts.append("preserve <on|off>")
    desc_parts = ["Toggle thinking"]
    if efforts:
        desc_parts.append(f"effort ({'|'.join(efforts)})")
    if caps.supports_preserve_reasoning is not False:
        desc_parts.append("preserve")
    return f"/thinking [{'|'.join(parts)}]", ", ".join(desc_parts)


def _complete_slash_names(
    prompt_text: str,
    *,
    router_mode: bool,
    thinking_caps: ThinkingCaps | None,
    skills: Sequence[Skill],
) -> list[CompletionItem]:
    needle = prompt_text.lower()
    if is_skill_command(needle):
        return _complete_skill_names(needle, skills)
    items: list[CompletionItem] = []
    for cmd in SLASH_COMMANDS:
        if cmd.name == "/unload" and not router_mode:
            continue
        if not cmd.name.startswith(needle):
            continue
        if cmd.name == "/thinking" and thinking_caps is not None:
            lbl, detail = _thinking_command_preview(thinking_caps)
        else:
            lbl = f"{cmd.name} {cmd.args}".strip()
            detail = cmd.description
        items.append(CompletionItem(insert_text=cmd.name, label=lbl, detail=detail))
    return items


def _complete_skill_names(needle: str, skills: Sequence[Skill]) -> list[CompletionItem]:
    return [
        CompletionItem(
            insert_text=f"{SKILL_COMMAND}{skill.name}",
            label=f"{SKILL_COMMAND}{skill.name}",
            detail=skill.description,
        )
        for skill in skills
        if f"{SKILL_COMMAND}{skill.name}".startswith(needle)
    ]


def _complete_model_cmd(
    cmd_lower: str,
    arg: str,
    models: list[ModelInfo],
    *,
    server_label: str = "",
) -> list[CompletionItem]:
    arg_needle = arg.strip().lower()
    items: list[CompletionItem] = []
    for m in sort_models(models):
        if arg_needle in m.id.lower():
            ctx = f" | ctx {m.n_ctx:,}" if m.n_ctx else ""
            badge = f"[{m.status}{ctx}]"
            detail = f"{server_label} {badge}" if server_label else badge
            items.append(
                CompletionItem(
                    insert_text=f"{cmd_lower} {m.id}",
                    label=m.id,
                    detail=detail,
                )
            )
    return items


def _complete_thinking_sub(
    cmd_lower: str,
    stripped: str,
    caps: ThinkingCaps,
    efforts: tuple[str, ...],
) -> list[CompletionItem]:
    needle = stripped.lower()
    on_def = " (server default)" if caps.default_enabled is True else ""
    off_def = " (server default)" if caps.default_enabled is False else ""
    candidates: list[CompletionItem] = [
        CompletionItem(
            insert_text=f"{cmd_lower} on",
            label="on",
            detail=f"Enable model thinking{on_def}",
        ),
        CompletionItem(
            insert_text=f"{cmd_lower} off",
            label="off",
            detail=f"Disable model thinking{off_def}",
        ),
    ]
    if efforts:
        def_eff = f" [default: {caps.default_effort}]" if caps.default_effort else ""
        candidates.append(
            CompletionItem(
                insert_text=f"{cmd_lower} effort ",
                label=f"effort ({'|'.join(efforts)})",
                detail=f"Set reasoning effort{def_eff}",
            )
        )
    if caps.supports_preserve_reasoning is not False:
        if caps.default_preserve is not None:
            def_pres = " [default: on]" if caps.default_preserve else " [default: off]"
        else:
            def_pres = ""
        candidates.append(
            CompletionItem(
                insert_text=f"{cmd_lower} preserve ",
                label="preserve",
                detail=f"Retain reasoning trace in history{def_pres}",
            )
        )
    candidates.append(
        CompletionItem(
            insert_text=f"{cmd_lower} default",
            label="default",
            detail="Reset thinking settings to server defaults",
        )
    )
    if needle and efforts:
        sub_names = {"on", "off", "effort", "preserve", "default"}
        for lvl in efforts:
            if lvl in sub_names:
                continue
            is_def = " (server default)" if caps.default_effort == lvl else ""
            candidates.append(
                CompletionItem(
                    insert_text=f"{cmd_lower} {lvl}",
                    label=lvl,
                    detail=f"Set reasoning effort to {lvl}{is_def}",
                )
            )
    return [c for c in candidates if c.label.lower().startswith(needle)]


def _complete_thinking_value(
    cmd_lower: str,
    sub_low: str,
    val_needle: str,
    caps: ThinkingCaps,
    efforts: tuple[str, ...],
) -> list[CompletionItem]:
    if sub_low == "effort":
        if not efforts:
            return []
        lvl_items = [
            CompletionItem(
                insert_text=f"{cmd_lower} effort {lvl}",
                label=lvl,
                detail=(
                    "Reasoning effort (server default)"
                    if caps.default_effort == lvl
                    else f"Set reasoning effort to {lvl}"
                ),
            )
            for lvl in efforts
        ]
        def_txt = f" ({caps.default_effort})" if caps.default_effort else ""
        lvl_items.append(
            CompletionItem(
                insert_text=f"{cmd_lower} effort default",
                label="default",
                detail=f"Use server default effort{def_txt}",
            )
        )
        return [c for c in lvl_items if c.label.lower().startswith(val_needle)]

    if sub_low == "preserve":
        if caps.supports_preserve_reasoning is False:
            return []
        on_def = " (server default)" if caps.default_preserve is True else ""
        off_def = " (server default)" if caps.default_preserve is False else ""
        if caps.default_preserve is not None:
            def_lbl = "on" if caps.default_preserve else "off"
            def_txt = f" ({def_lbl})"
        else:
            def_txt = ""
        pres_items = [
            CompletionItem(
                insert_text=f"{cmd_lower} preserve on",
                label="on",
                detail=f"Keep reasoning_content in multi-turn history{on_def}",
            ),
            CompletionItem(
                insert_text=f"{cmd_lower} preserve off",
                label="off",
                detail=f"Strip prior reasoning_content in history{off_def}",
            ),
            CompletionItem(
                insert_text=f"{cmd_lower} preserve default",
                label="default",
                detail=f"Use server default preserve{def_txt}",
            ),
        ]
        return [c for c in pres_items if c.label.lower().startswith(val_needle)]

    return []


def _complete_thinking_cmd(
    cmd_lower: str,
    arg: str,
    thinking_caps: ThinkingCaps | None,
) -> list[CompletionItem]:
    caps = thinking_caps or ThinkingCaps()
    if caps.supports_thinking is False:
        return []
    efforts = available_effort_levels(caps)
    stripped = arg.lstrip(" ")
    if " " not in stripped:
        return _complete_thinking_sub(cmd_lower, stripped, caps, efforts)
    sub, rest = stripped.split(" ", 1)
    return _complete_thinking_value(
        cmd_lower, sub.lower(), rest.strip().lower(), caps, efforts
    )


def _complete_tools_cmd(arg: str) -> list[CompletionItem]:
    needle = arg.strip().lower()
    tool_items = [
        CompletionItem(
            insert_text="/tools on",
            label="on",
            detail="Enable agent tool calling",
        ),
        CompletionItem(
            insert_text="/tools off",
            label="off",
            detail="Disable agent tool calling (chat-only mode)",
        ),
    ]
    return [c for c in tool_items if c.label.startswith(needle)]


def _complete_readonly_cmd(arg: str) -> list[CompletionItem]:
    needle = arg.strip().lower()
    ro_items = [
        CompletionItem(
            insert_text="/readonly on",
            label="on",
            detail="Enable read-only mode (disable file writes and shell)",
        ),
        CompletionItem(
            insert_text="/readonly off",
            label="off",
            detail="Disable read-only mode (allow all enabled tools)",
        ),
    ]
    return [c for c in ro_items if c.label.startswith(needle)]


def _complete_tree_cmd(arg: str, tree: ConversationTree | None) -> list[CompletionItem]:
    if tree is None or not tree.has_history():
        return []
    needle = arg.strip().lstrip("#").lower()
    tree_items: list[CompletionItem] = []
    for row in tree.flatten():
        n = row.node
        id_str = str(n.id)
        if needle and not (
            id_str.startswith(needle) or needle in n.summary.lower() or needle in n.kind
        ):
            continue
        icon = tree_node_icon(n.kind)
        lbl = f"#{n.id} {icon} {truncate_display(n.summary, 40)}"
        det_parts: list[str] = []
        if row.is_current:
            det_parts.append("current")
        if n.tool_count:
            det_parts.append("1 tool" if n.tool_count == 1 else f"{n.tool_count} tools")
        if n.total_tokens:
            det_parts.append(f"{n.total_tokens:,} tok")
        detail = f"[{' · '.join(det_parts)}]" if det_parts else n.kind
        tree_items.append(
            CompletionItem(
                insert_text=f"/tree {n.id}",
                label=lbl,
                detail=detail,
            )
        )
    return tree_items


def _complete_session_cmd(
    cmd_lower: str,
    arg: str,
    sessions: list[SessionSummary] | None,
) -> list[CompletionItem]:
    if not sessions:
        return []
    needle = arg.strip().lower()
    sess_items: list[CompletionItem] = []
    for s in sessions:
        if needle and not (
            needle in s.id.lower()
            or needle in (s.model or "").lower()
            or needle in s.workspace.lower()
        ):
            continue
        short_id = s.id[:8]
        turns = "1 turn" if s.turn_count == 1 else f"{s.turn_count} turns"
        rel = format_relative_time(s.updated_at)
        model_part = f" · {s.model}" if s.model else ""
        sess_items.append(
            CompletionItem(
                insert_text=f"{cmd_lower} {short_id}",
                label=short_id,
                detail=f"[{turns} · {rel}{model_part}]",
            )
        )
    return sess_items


def _complete_context_cmd(arg: str) -> list[CompletionItem]:
    needle = arg.strip().lower()
    ctx_items = [
        CompletionItem(
            insert_text="/context summary",
            label="summary",
            detail="Show the compacted conversation summary in context",
        ),
        CompletionItem(
            insert_text="/context full",
            label="full",
            detail="Show full verbatim messages currently in context",
        ),
    ]
    return [c for c in ctx_items if c.label.startswith(needle)]


def _complete_todo_cmd(arg: str) -> list[CompletionItem]:
    needle = arg.strip().lower()
    if "clear".startswith(needle):
        return [
            CompletionItem(
                insert_text="/todo clear",
                label="clear",
                detail="Clear the active task todo list",
            )
        ]
    return []


def get_completions(
    prompt_text: str,
    *,
    models: list[ModelInfo],
    router_mode: bool,
    server_label: str = "",
    thinking_caps: ThinkingCaps | None = None,
    tree: ConversationTree | None = None,
    sessions: list[SessionSummary] | None = None,
    skills: Sequence[Skill] = (),
) -> list[CompletionItem]:
    """Return matching slash command, skill, session, tree, thinking, or model items."""
    if not prompt_text.startswith("/") or "\n" in prompt_text:
        return []

    if " " not in prompt_text:
        return _complete_slash_names(
            prompt_text,
            router_mode=router_mode,
            thinking_caps=thinking_caps,
            skills=skills,
        )

    cmd_prefix, arg = prompt_text.split(" ", 1)
    cmd_lower = cmd_prefix.lower()
    if router_mode and cmd_lower in ("/model", "/unload"):
        return _complete_model_cmd(cmd_lower, arg, models, server_label=server_label)
    if cmd_lower in ("/thinking", "/think"):
        return _complete_thinking_cmd(cmd_lower, arg, thinking_caps)
    if cmd_lower == "/tools":
        return _complete_tools_cmd(arg)
    if cmd_lower in ("/readonly", "/read-only"):
        return _complete_readonly_cmd(arg)
    if cmd_lower == "/tree":
        return _complete_tree_cmd(arg, tree)
    if cmd_lower in ("/resume", "/sessions"):
        return _complete_session_cmd(cmd_lower, arg, sessions)
    if cmd_lower == "/context":
        return _complete_context_cmd(arg)
    if cmd_lower == "/todo":
        return _complete_todo_cmd(arg)
    return []
