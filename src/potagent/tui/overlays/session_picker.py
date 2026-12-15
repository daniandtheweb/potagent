"""The /resume picker: reopen a saved session."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.sessions import list_sessions
from potagent.tui.overlays.base import KeyReader, PickerOverlay, run_overlay
from potagent.ui.ansi import DIM
from potagent.ui.pickers import SessionPickerState, render_session_picker

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def open_session_picker(tui: InlineTUI, next_key: KeyReader) -> None:
    """Open the saved-session picker with workspace/all-workspace toggling."""
    if tui._sessions_dir is None:
        tui._append_chat(tui._c(DIM, "Session saving is disabled in this mode."), "")
        return

    all_ws = False
    sessions = list_sessions(
        tui._sessions_dir, workspace=tui.config.workspace, all_workspaces=False
    )
    if not sessions:
        all_ws_list = list_sessions(tui._sessions_dir, all_workspaces=True)
        if not all_ws_list:
            tui._append_chat(tui._c(DIM, "No saved sessions yet."), "")
            return
        sessions = all_ws_list
        all_ws = True

    active_id = (
        tui._session.session_id
        if tui._session is not None and tui._session.saved
        else None
    )
    picker = SessionPickerState(
        sessions,
        active_session_id=active_id,
        all_workspaces=all_ws,
    )

    def _toggle_scope() -> None:
        nonlocal all_ws
        assert tui._sessions_dir is not None
        all_ws = not all_ws
        refreshed = list_sessions(
            tui._sessions_dir,
            workspace=tui.config.workspace,
            all_workspaces=all_ws,
        )
        picker.set_sessions(refreshed, all_workspaces=all_ws)

    box = PickerOverlay(picker, render_session_picker, on_tab=_toggle_scope)
    if run_overlay(tui, box, next_key):
        selected = picker.selected_session()
        if selected is not None:
            tui._resume_session_path(selected.path)
