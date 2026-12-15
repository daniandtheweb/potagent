"""The /model picker: choose a model on the router and load it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.providers.types import LlamaError
from potagent.tui.overlays.base import KeyReader, PickerOverlay, run_overlay
from potagent.ui.ansi import RED, YELLOW
from potagent.ui.pickers import ModelPickerState, render_model_picker

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def open_model_picker(tui: InlineTUI, next_key: KeyReader) -> None:
    """Fetch router models and open an interactive model picker."""
    try:
        tui.models = tui._server_call(tui.client.list_models, note="Fetching models...")
    except LlamaError as exc:
        tui._append_chat(tui._c(RED, f"[error] {exc}"), "")
        return

    if not tui.models:
        tui._append_chat(tui._c(YELLOW, "No models reported by server."), "")
        return

    picker = ModelPickerState(
        tui.models,
        active_model=tui.active_model,
        server_label=tui.server.display_label,
    )
    box = PickerOverlay(picker, render_model_picker, max_visible=10)
    if run_overlay(tui, box, next_key):
        selected = picker.selected_id()
        if selected is not None:
            tui._switch_and_load_model(selected)
