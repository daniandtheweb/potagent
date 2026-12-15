"""The /tree picker: jump to an earlier point of the conversation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.tui.overlays.base import KeyReader, PickerOverlay, run_overlay
from potagent.ui.ansi import DIM
from potagent.ui.pickers import TreePickerState, render_tree_picker

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def open_tree_picker(tui: InlineTUI, next_key: KeyReader) -> None:
    """Open the conversation-tree branch picker."""
    rows_list = tui._tree.flatten()
    if len(rows_list) <= 1:
        tui._append_chat(
            tui._c(
                DIM,
                "No conversation history yet. Send a message to start the tree.",
            ),
            "",
        )
        return

    picker = TreePickerState(rows_list)
    if run_overlay(tui, PickerOverlay(picker, render_tree_picker), next_key):
        selected = picker.selected_id()
        if selected is not None:
            tui._navigate_to_tree_node(selected)
