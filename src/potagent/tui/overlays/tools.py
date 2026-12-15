"""The /tools panel: the agent tools and whether they are on."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.tui.overlays import base
from potagent.tui.overlays.base import KeyReader
from potagent.ui.ansi import truncate_display

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def show_tools(tui: InlineTUI, next_key: KeyReader) -> None:
    """Show every agent tool with its risk and the first sentence about it."""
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
