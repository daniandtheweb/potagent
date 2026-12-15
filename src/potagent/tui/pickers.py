"""Interactive modal pickers and asynchronous model switching."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from potagent.providers.llamacpp.thinking import merge_thinking_defaults
from potagent.providers.models import model_vision
from potagent.providers.types import LlamaError, ModelInfo, ThinkingCaps
from potagent.sessions import list_sessions
from potagent.tui.completions import available_effort_levels
from potagent.ui.ansi import DIM, GREEN, RED, YELLOW
from potagent.ui.pickers import (
    ModelPickerState,
    SessionPickerState,
    TreePickerState,
    render_model_picker,
    render_session_picker,
    render_tree_picker,
)

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def _apply_picker_key(
    tui: InlineTUI,
    picker: Any,
    kind: str,
    val: str,
    rows: int,
    on_tab: Callable[[], None] | None,
) -> bool | None:
    if kind in ("esc", "ctrl+c", "ctrl+d", "eof"):
        return False
    if kind == "enter":
        return True
    if kind == "page_up":
        tui._scroll_lines(max(1, (rows - 5) // 2))
    elif kind == "page_down":
        tui._scroll_lines(-max(1, (rows - 5) // 2))
    elif kind == "tab" and on_tab is not None:
        on_tab()
    elif kind == "up":
        picker.move(-1)
    elif kind == "down":
        picker.move(1)
    elif kind == "backspace":
        if picker.query:
            picker.set_query(picker.query[:-1])
    elif kind == "ctrl+u":
        picker.set_query("")
    elif kind in ("char", "paste"):
        picker.set_query(picker.query + val.replace("\n", ""))
    return None


def run_picker_loop(
    tui: InlineTUI,
    picker: Any,
    render_fn: Callable[..., tuple[list[str], int, int]],
    next_key: Callable[[], tuple[str, str]],
    *,
    max_cap: int = 12,
    on_tab: Callable[[], None] | None = None,
) -> bool:
    """Drive a modal picker loop until Enter confirms or Esc/Ctrl+C cancels."""

    def _draw() -> None:
        with tui._render_lock:
            cols, rows = tui._get_size()
            max_vis = max(3, min(max_cap, rows - 8))
            lines, c_row, c_col = render_fn(
                picker,
                width=cols,
                max_visible=max_vis,
                use_color=tui._use_color,
            )
            tui._render_frame(lines, c_row, c_col)

    # While the picker is open, tui._draw_footer() (also called from the model
    # loader thread) repaints the picker instead of the normal prompt frame.
    prev_modal = tui._modal_draw
    tui._modal_draw = _draw
    try:
        while True:
            _draw()
            kind, val = next_key()

            if kind == "mouse":
                tui._handle_mouse(val)
                continue
            if kind == "resize":
                tui._selection = None
                continue

            with tui._render_lock:
                tui._selection = None
                tui._selecting = False
                tui._hint_notice = None
                _cols, rows = tui._get_size()
                decision = _apply_picker_key(tui, picker, kind, val, rows, on_tab)
            if decision is not None:
                return decision
    finally:
        tui._modal_draw = prev_modal


def open_model_picker(tui: InlineTUI, next_key: Callable[[], tuple[str, str]]) -> None:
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
    if run_picker_loop(tui, picker, render_model_picker, next_key, max_cap=10):
        selected = picker.selected_id()
        if selected is not None:
            tui._switch_and_load_model(selected)


def open_tree_picker(tui: InlineTUI, next_key: Callable[[], tuple[str, str]]) -> None:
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
    if run_picker_loop(tui, picker, render_tree_picker, next_key):
        selected = picker.selected_id()
        if selected is not None:
            tui._navigate_to_tree_node(selected)


def open_session_picker(
    tui: InlineTUI, next_key: Callable[[], tuple[str, str]]
) -> None:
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

    if run_picker_loop(
        tui, picker, render_session_picker, next_key, on_tab=_toggle_scope
    ):
        selected = picker.selected_session()
        if selected is not None:
            tui._resume_session_path(selected.path)


def _apply_model_load_error(
    tui: InlineTUI, target_id: str, gen: int, exc: LlamaError
) -> None:
    with tui._render_lock:
        if gen != tui._load_gen:
            return
        tui._loading_model = None
        tui._status_note = None
        err = f"[error] Failed to load {target_id}: {exc}"
        tui._append_chat(tui._c(RED, err), "")
        # n_ctx and thinking caps still describe the previous model, so fall
        # back to it instead of leaving the failed model active.
        if tui.active_model == target_id and tui._ready_model != target_id:
            tui.active_model = tui._ready_model
            if tui._ready_model:
                tui._append_chat(tui._c(DIM, f"Staying on {tui._ready_model}."), "")
        if tui._pending_prompts:
            tui._pending_prompts.clear()
            tui._append_chat(
                tui._c(
                    RED,
                    "[error] Cancelled queued request(s): model failed to load.",
                ),
                "",
            )
        tui._loading_done.set()
        tui._wake_flag[0] = True
    tui._draw_footer()


def cancel_model_load(tui: InlineTUI) -> None:
    """Stop waiting for an in-flight model load (Esc) and keep the old model.

    The server may still finish loading the model in the background; bumping
    the generation makes the loader thread's eventual result a no-op here.
    """
    with tui._render_lock:
        target_id = tui._loading_model
        if target_id is None:
            return
        tui._load_gen += 1
        tui._loading_model = None
        tui._status_note = None
        if tui.active_model == target_id and tui._ready_model != target_id:
            tui.active_model = tui._ready_model
        note = f"[cancelled loading {target_id}]"
        if tui._ready_model:
            note += f" Staying on {tui._ready_model}."
        tui._append_chat(tui._c(DIM, note), "")
        if tui._pending_prompts:
            dropped = len(tui._pending_prompts)
            tui._pending_prompts.clear()
            tui._append_chat(tui._c(DIM, f"[dropped {dropped} queued request(s)]"), "")
        tui._loading_done.set()
    tui._draw_footer()


def _maybe_warn_effort_mismatch(
    tui: InlineTUI, target_id: str, new_caps: ThinkingCaps
) -> None:
    eff = tui.config.thinking_effort
    if not eff:
        return
    unsupported = (
        new_caps.supports_thinking is False
        or new_caps.supports_reasoning_effort is False
        or eff in new_caps.effort_rejected
        or (new_caps.effort_levels and eff not in new_caps.effort_levels)
    )
    if not unsupported:
        return
    eff_opts = available_effort_levels(new_caps)
    if eff_opts:
        note = (
            f"Note: {target_id} supports effort [{', '.join(eff_opts)}]; "
            f"configured '{eff}' will be omitted."
        )
    else:
        note = (
            f"Note: {target_id} does not support reasoning "
            f"effort '{eff}'; it will be omitted."
        )
    tui._append_chat(tui._c(YELLOW, note))


def _apply_model_loaded(
    tui: InlineTUI,
    target_id: str,
    gen: int,
    models: list[ModelInfo],
    new_ctx: int | None,
    new_caps: ThinkingCaps,
    new_vision: bool | None,
) -> None:
    with tui._render_lock:
        if gen != tui._load_gen:
            return
        tui._loading_model = None
        tui._status_note = None
        tui.models = models
        tui.active_model = target_id
        tui._ready_model = target_id
        tui.n_ctx = new_ctx
        tui.thinking_caps = new_caps
        tui.vision = new_vision
        ctx_txt = f" (ctx {new_ctx:,})" if new_ctx else ""
        tui._append_chat(tui._c(GREEN, f"Ready: {target_id}{ctx_txt}"))
        _maybe_warn_effort_mismatch(tui, target_id, new_caps)
        if new_ctx and tui.last_total_tokens > new_ctx:
            tui._append_chat(
                tui._c(
                    YELLOW,
                    f"Warning: conversation ({tui.last_total_tokens:,} tok) "
                    f"exceeds {target_id} context ({new_ctx:,}). "
                    "Use /clear if needed.",
                )
            )
        tui._append_chat("")
        tui._loading_done.set()
        tui._wake_flag[0] = True
    tui._draw_footer()


def switch_and_load_model(tui: InlineTUI, target_id: str) -> None:
    """Switch active router model and wait asynchronously until loaded."""
    with tui._render_lock:
        tui._load_gen += 1
        gen = tui._load_gen
        tui._loading_model = target_id
        tui.active_model = target_id
        tui._loading_done.clear()
        tui._status_note = f"Loading {target_id}..."
        tui._append_chat(tui._c(DIM, f"Switching to {target_id} (loading)..."))
    tui._draw_footer()

    last_poll_draw = [0.0]

    def _on_poll(status: str, elapsed: float) -> None:
        now = time.monotonic()
        if now - last_poll_draw[0] < 0.5:
            return
        last_poll_draw[0] = now
        with tui._render_lock:
            if gen != tui._load_gen:
                return
            q = len(tui._pending_prompts)
            q_txt = f" • {q} queued" if q else ""
            tui._status_note = (
                f"Loading {target_id} ({status}, {int(elapsed)}s){q_txt}..."
            )
        tui._draw_footer()

    def _load_worker() -> None:
        try:
            loaded_info = tui.client.wait_until_model_loaded(
                target_id, on_poll=_on_poll
            )
            models = tui.client.list_models()
            matched_info = (
                next((m for m in models if m.id == target_id), None) or loaded_info
            )
            new_ctx: int | None = loaded_info.n_ctx
            new_caps = merge_thinking_defaults(ThinkingCaps(), matched_info)
            new_vision = model_vision(None, matched_info)
            try:
                props = tui.client.get_model_props_when_ready(target_id)
                if props.n_ctx:
                    new_ctx = props.n_ctx
                new_caps = merge_thinking_defaults(props.thinking_caps, matched_info)
                new_vision = model_vision(props, matched_info)
            except LlamaError:
                pass
        except LlamaError as exc:
            _apply_model_load_error(tui, target_id, gen, exc)
            return

        _apply_model_loaded(tui, target_id, gen, models, new_ctx, new_caps, new_vision)

    threading.Thread(target=_load_worker, daemon=True).start()
