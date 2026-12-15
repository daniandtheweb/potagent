"""The /help panel: every slash command in a table."""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

from potagent.tui.completions import SLASH_COMMANDS
from potagent.tui.overlays import base
from potagent.tui.overlays.base import KeyReader
from potagent.ui.ansi import CYAN, DIM, RESET, display_width, pad_display

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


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


def show_help(tui: InlineTUI, next_key: KeyReader) -> None:
    """Show the table of slash commands."""
    cols, _ = tui._get_size()
    body = help_table(base.panel_text_width(cols), use_color=tui._use_color)
    base.show_panel(tui, "Commands", body, next_key)
