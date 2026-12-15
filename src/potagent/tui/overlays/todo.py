"""The /todo panel: the model's task list."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.tui.overlays import base
from potagent.tui.overlays.base import KeyReader

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def show_todo(tui: InlineTUI, next_key: KeyReader) -> None:
    """Show the todo items, or a notice when there are none."""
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
