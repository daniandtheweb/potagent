"""SGR mouse, scrolling, block toggling, and clipboard selection helpers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from potagent.tui.view import expand_chat_lines
from potagent.ui.ansi import strip_ansi
from potagent.ui.input import parse_sgr_mouse
from potagent.ui.selection import (
    RowMeta,
    Selection,
    clip_selection_start,
    extract_selected_text,
    find_line_selection,
    find_word_span,
)

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI

MULTI_CLICK_WINDOW = 0.45
# While a selection is dragged against the top or the bottom of the chat,
# the chat scrolls this many rows, this often (seconds)
AUTOSCROLL_ROWS = 2
AUTOSCROLL_INTERVAL = 0.05


def scroll_lines(tui: InlineTUI, delta: int) -> None:
    """Adjust main chat scroll offset and clear any active text selection."""
    tui._selection = None
    tui._selecting = False
    if delta > 0:
        tui._scroll_offset += delta
    else:
        tui._scroll_offset = max(0, tui._scroll_offset + delta)


def is_thinking_collapsed(tui: InlineTUI, thinking_id: int) -> bool:
    """Return whether a finalized or streaming thinking block is collapsed."""
    if thinking_id == -1:
        return tui._streaming_thinking_collapsed
    for entry in tui._chat_entries:
        if entry.entry_id == thinking_id:
            return entry.collapsed
    return False


def toggle_thinking(tui: InlineTUI, thinking_id: int) -> None:
    """Toggle collapsed state for a finalized or streaming thinking block."""
    if thinking_id == -1:
        tui._streaming_thinking_collapsed = not tui._streaming_thinking_collapsed
        return
    for entry in tui._chat_entries:
        if entry.entry_id == thinking_id:
            entry.collapsed = not entry.collapsed
            return


def toggle_tool(tui: InlineTUI, block_id: str) -> None:
    """Toggle collapsed state for a tool, context, or streaming tool block."""
    with tui._render_lock:
        if block_id.startswith("t") and block_id[1:].isdigit():
            target_id = int(block_id[1:])
            for entry in tui._chat_entries:
                if entry.kind == "tool" and entry.entry_id == target_id:
                    entry.collapsed = not entry.collapsed
                    return
        elif block_id.startswith("x") and block_id[1:].isdigit():
            target_id = int(block_id[1:])
            for entry in tui._chat_entries:
                if entry.kind == "context" and entry.entry_id == target_id:
                    entry.collapsed = not entry.collapsed
                    return
        elif block_id.startswith("stream:t"):
            if block_id in tui._toggled_stream_tools:
                tui._toggled_stream_tools.remove(block_id)
            else:
                tui._toggled_stream_tools.add(block_id)


def toggle_todo(tui: InlineTUI) -> None:
    """Toggle collapsed state for the footer todo list."""
    with tui._render_lock:
        tui._todos_collapsed = not tui._todos_collapsed


def _copy_rows(
    tui: InlineTUI, plain_rows: list[str], meta: list[RowMeta], sel: Selection
) -> None:
    cols, _rows = tui._get_size()
    extracted = extract_selected_text(
        plain_rows,
        sel,
        cols,
        row_min_cols=[m.min_col for m in meta],
        row_max_cols=[m.max_col for m in meta],
    )
    if extracted:
        tui._clipboard_fn(extracted)
        tui._hint_notice = f"Copied {len(extracted)} chars"


def copy_selection(tui: InlineTUI, sel: Selection) -> None:
    """Extract selected text from the last rendered frame and copy it."""
    tui._selection = sel
    _copy_rows(tui, tui._last_frame_plain, tui._last_frame_meta, sel)


def _copy_scrolled_selection(tui: InlineTUI, sel: Selection) -> None:
    """
    Copy a selection whose start was scrolled out of view. The frame holds
    only a part of it, so its rows are taken from the chat itself.
    """
    cols, _rows = tui._get_size()
    height = tui._chat_height
    top = min(sel.start_row, sel.end_row)
    bottom = max(sel.start_row, sel.end_row)
    with tui._render_lock:
        lines, meta = expand_chat_lines(
            tui, cols, max_rows=tui._scroll_offset + height - top
        )
    # The chat line that screen row `top` shows, or would show
    first = max(0, len(lines) - tui._scroll_offset - height + top)
    last = first + bottom - top + 1
    in_rows = Selection(
        sel.start_row - top,
        sel.start_col,
        sel.end_row - top,
        sel.end_col,
        rectangular=sel.rectangular,
    )
    plain_rows = [strip_ansi(line) for line in lines[first:last]]
    _copy_rows(tui, plain_rows, meta[first:last], in_rows)
    tui._selection = clip_selection_start(sel, height - 1, cols)


def autoscroll_selection(tui: InlineTUI) -> bool:
    """
    Scroll the chat a step while a selection is dragged against its top or
    its bottom, and tell whether it did. A terminal reports the mouse only
    when it moves, so this is called on a timer for as long as it is held
    there: the wake flag asks the key reader for the next call.
    """
    if not tui._selecting or tui._selection is None or not tui._drag_edge:
        return False
    tui._wake_flag[0] = True
    now = time.monotonic()
    if now - tui._autoscrolled_at < AUTOSCROLL_INTERVAL:
        return False
    tui._autoscrolled_at = now
    # The frame drawn next keeps the offset inside the chat
    tui._scroll_offset = max(0, tui._scroll_offset + tui._drag_edge * AUTOSCROLL_ROWS)
    return True


def _handle_wheel(tui: InlineTUI, action: str, row: int) -> bool:
    with tui._render_lock:
        if 0 <= row < len(tui._last_frame_meta):
            bid = tui._last_frame_meta[row].code_block_id
            if bid is not None and tui._code_max_scrolls.get(bid, 0) > 0:
                max_s = tui._code_max_scrolls[bid]
                cur_s = tui._code_scrolls.get(bid, 0)
                step = -3 if action == "wheel_up" else 3
                new_s = max(0, min(cur_s + step, max_s))
                if new_s != cur_s:
                    tui._code_scrolls[bid] = new_s
                    if new_s < max_s:
                        tui._code_unpinned.add(bid)
                        tui._code_snap_bottom.discard(bid)
                    else:
                        tui._code_unpinned.discard(bid)
                    tui._selection = None
                    tui._selecting = False
                    return True
                if action == "wheel_down":
                    tui._code_unpinned.discard(bid)
    tui._scroll_lines(3 if action == "wheel_up" else -3)
    return True


def _clear_click_selection(tui: InlineTUI) -> None:
    tui._selecting = False
    tui._selection = None
    tui._click_count = 0


def _handle_meta_click(tui: InlineTUI, row: int, col: int, now: float) -> bool:
    if not (0 <= row < len(tui._last_frame_meta)):
        return False
    meta_row = tui._last_frame_meta[row]
    if (
        meta_row.code_block_id is not None
        and meta_row.copy_span is not None
        and meta_row.copy_span[0] <= col <= meta_row.copy_span[1]
    ):
        raw_code = tui._code_contents.get(meta_row.code_block_id, "")
        tui._clipboard_fn(raw_code)
        tui._copied_code_id = meta_row.code_block_id
        tui._copied_code_until = now + 2.0
        tui._hint_notice = f"Copied code ({len(raw_code)} chars)"
        _clear_click_selection(tui)
        return True

    if (
        meta_row.code_block_id is not None
        and meta_row.tool_toggle_span is not None
        and meta_row.tool_toggle_span[0] <= col <= meta_row.tool_toggle_span[1]
    ):
        toggle_tool(tui, meta_row.code_block_id)
        _clear_click_selection(tui)
        return True

    if (
        meta_row.todo_toggle_span is not None
        and meta_row.todo_toggle_span[0] <= col <= meta_row.todo_toggle_span[1]
    ):
        toggle_todo(tui)
        _clear_click_selection(tui)
        return True

    tid = meta_row.thinking_id
    if tid is not None and is_thinking_collapsed(tui, tid):
        _clear_click_selection(tui)
        toggle_thinking(tui, tid)
        return True
    return False


def _handle_multi_click(tui: InlineTUI, row: int, col: int) -> bool:
    tui._selecting = False
    if not (0 <= row < len(tui._last_frame_plain)):
        return True
    has_meta = row < len(tui._last_frame_meta)
    min_c = tui._last_frame_meta[row].min_col if has_meta else 0
    if tui._click_count == 2:
        span = find_word_span(tui._last_frame_plain[row], col, min_col=min_c)
        if span is not None:
            copy_selection(tui, Selection(row, span[0], row, span[1]))
        else:
            tui._selection = None
        return True

    max_c = tui._last_frame_meta[row].max_col if has_meta else None
    cols, _rows = tui._get_size()
    sel = find_line_selection(
        tui._last_frame_plain[row],
        row,
        cols,
        min_col=min_c,
        max_col=max_c,
    )
    if sel is not None:
        copy_selection(tui, sel)
    else:
        tui._selection = None
    return True


def _handle_press(tui: InlineTUI, row: int, col: int, alt_held: bool) -> bool:
    now = tui._clock_fn()
    if (
        not alt_held
        and tui._last_click_pos is not None
        and (now - tui._last_click_time) <= MULTI_CLICK_WINDOW
        and tui._last_click_pos[0] == row
        and abs(tui._last_click_pos[1] - col) <= 1
    ):
        tui._click_count = (tui._click_count % 3) + 1
    else:
        tui._click_count = 1
    tui._last_click_time = now
    tui._last_click_pos = (row, col)
    tui._hint_notice = None
    tui._select_anchor = None
    tui._drag_edge = 0

    if not alt_held and _handle_meta_click(tui, row, col, now):
        return True
    if not alt_held and tui._click_count in (2, 3):
        return _handle_multi_click(tui, row, col)

    tui._selection = Selection(row, col, row, col, rectangular=alt_held)
    tui._selecting = True
    # A selection in the chat follows its text when the chat scrolls; one in
    # a box stays where the box is.
    if row < tui._chat_height and tui._overlay is None:
        tui._select_anchor = tui._scroll_offset + tui._chat_height - 1 - row
    return True


def _handle_drag(tui: InlineTUI, row: int, col: int, alt_held: bool) -> bool:
    if not tui._selecting or tui._selection is None:
        return False
    if tui._select_anchor is not None:
        # A selection started in the chat stays in it, and scrolls it when
        # dragged to its first row or below its last one
        last_row = tui._chat_height - 1
        tui._drag_edge = 1 if row <= 0 else -1 if row > last_row else 0
        row = max(0, min(row, last_row))
        autoscroll_selection(tui)
    tui._selection = Selection(
        tui._selection.start_row,
        tui._selection.start_col,
        row,
        col,
        rectangular=tui._selection.rectangular or alt_held,
    )
    return True


def _handle_release(tui: InlineTUI, row: int, col: int) -> bool:
    if not tui._selecting or tui._selection is None:
        return False
    tui._selecting = False
    tui._drag_edge = 0
    anchored = tui._select_anchor is not None
    tui._select_anchor = None
    last_row = tui._chat_height - 1
    if anchored:
        row = max(0, min(row, last_row))
    sel = Selection(
        tui._selection.start_row,
        tui._selection.start_col,
        row,
        col,
        rectangular=tui._selection.rectangular,
    )
    if (sel.start_row, sel.start_col) == (sel.end_row, sel.end_col):
        tui._selection = None
        if 0 <= row < len(tui._last_frame_meta):
            tid = tui._last_frame_meta[row].thinking_id
            if tid is not None:
                toggle_thinking(tui, tid)
        return True
    if anchored and not 0 <= sel.start_row <= last_row:
        _copy_scrolled_selection(tui, sel)
    else:
        copy_selection(tui, sel)
    return True


def _handle_overlay_mouse(
    tui: InlineTUI, action: str, row: int, col: int
) -> bool | None:
    """
    The mouse while a box is open: the wheel scrolls the box wherever the
    pointer is, and presses outside the box are ignored. None leaves the
    event to the usual handling.
    """
    rect = tui._overlay_rect
    with tui._render_lock:
        if action in ("wheel_up", "wheel_down") and tui._overlay is not None:
            tui._overlay.scroll(-3 if action == "wheel_up" else 3)
            tui._selection = None
            tui._selecting = False
            return True
    if action == "press":
        if rect is None:
            return False
        top, left, height, width = rect
        if not (top <= row < top + height and left <= col < left + width):
            return False
    return None


def _clamp_to_overlay(tui: InlineTUI, row: int) -> int:
    """row moved onto the box, so a drag past it selects nothing outside."""
    rect = tui._overlay_rect
    if rect is None:
        return row
    top, _left, height, _width = rect
    return max(top, min(row, top + height - 1))


def handle_mouse(tui: InlineTUI, seq: str) -> bool:
    """Handle an SGR mouse escape sequence and return whether UI state changed."""
    parsed = parse_sgr_mouse(seq)
    if parsed is None:
        return False
    action, row, col, alt_held = parsed
    if tui._overlay is not None:
        handled = _handle_overlay_mouse(tui, action, row, col)
        if handled is not None:
            return handled
        row = _clamp_to_overlay(tui, row)
    if action in ("wheel_up", "wheel_down"):
        return _handle_wheel(tui, action, row)
    if action == "press":
        return _handle_press(tui, row, col, alt_held)
    if action == "drag":
        return _handle_drag(tui, row, col, alt_held)
    if action == "release":
        return _handle_release(tui, row, col)
    return False
