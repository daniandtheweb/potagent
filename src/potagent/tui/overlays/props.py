"""The /props panel: what the server reports about the active model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.providers.models import model_vision
from potagent.providers.types import LlamaError
from potagent.tui.overlays import base
from potagent.tui.overlays.base import KeyReader
from potagent.tui.overlays.thinking import thinking_caps_lines
from potagent.ui.ansi import DIM, RED

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def show_props(tui: InlineTUI, next_key: KeyReader) -> None:
    """
    Fetch the active model's properties, keep what they tell about its
    context, thinking and vision, and show them. Errors go to the chat.
    """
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
