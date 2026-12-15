"""The /thinking panel and the text that describes thinking settings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.providers.types import ThinkingCaps
from potagent.tui.completions import available_effort_levels
from potagent.tui.overlays import base
from potagent.tui.overlays.base import KeyReader
from potagent.ui.ansi import DIM

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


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


def show_thinking(tui: InlineTUI, next_key: KeyReader) -> None:
    """Show the thinking settings, what the model supports, and the usage."""
    caps = tui.thinking_caps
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
