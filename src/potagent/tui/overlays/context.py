"""The /context panels: what the model sees, the summary, one message."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.compaction import extract_compaction_summary
from potagent.context_view import format_context_view
from potagent.tui.overlays import base
from potagent.tui.overlays.base import KeyReader
from potagent.ui.ansi import YELLOW
from potagent.ui.panels import style_context_lines

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def _show_styled(tui: InlineTUI, title: str, body: str, next_key: KeyReader) -> None:
    """Show a context view, coloured like the context boxes in the chat."""
    styled = "\n".join(style_context_lines(body, use_color=tui._use_color))
    base.show_panel(tui, title, styled, next_key)


def show_context(tui: InlineTUI, full: bool, next_key: KeyReader) -> None:
    """
    Show the messages in context with their token counts, or every message
    in full when full is set.
    """
    body = format_context_view(
        tui.messages,
        mode="full" if full else "overview",
        n_ctx=tui.n_ctx,
        reported_tokens=tui.last_total_tokens,
        auto_compact=tui.config.auto_compact,
        compact_threshold=tui.config.compact_threshold,
        implicit_system_prompt=tui._implicit_system_prompt(),
        tool_schemas=tui._active_tool_schemas(),
    )
    title = "Full Context" if full else "Context"
    _show_styled(tui, f"{title} ({len(tui.messages)} msgs)", body, next_key)


def show_summary(tui: InlineTUI, next_key: KeyReader) -> None:
    """Show the compaction summary, or a notice when there is none."""
    summary = extract_compaction_summary(tui.messages)
    if not summary:
        tui._hint_notice = "No compaction summary in current context."
        return
    _show_styled(tui, "Compacted Summary", summary, next_key)


def show_message(tui: InlineTUI, index: int, next_key: KeyReader) -> None:
    """Show message number index in full; a bad index is reported in the chat."""
    try:
        body = format_context_view(
            tui.messages,
            message_index=index,
            implicit_system_prompt=tui._implicit_system_prompt(),
        )
    except IndexError as exc:
        tui._append_chat(tui._c(YELLOW, str(exc)), "")
        return
    _show_styled(tui, f"Context Message #{index}", body, next_key)
