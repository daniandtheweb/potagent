"""SGR mouse, scrolling, block toggling, and clipboard selection helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.ui.input import parse_sgr_mouse
from potagent.ui.selection import (
    Selection,
    extract_selected_text,
    find_line_selection,
    find_word_span,
)

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI

MULTI_CLICK_WINDOW = 0.45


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


def copy_selection(tui: InlineTUI, sel: Selection) -> None:
    """Extract selected text from the last rendered frame and copy it."""
    tui._selection = sel
    cols, _rows = tui._get_size()
    min_cols = [m.min_col for m in tui._last_frame_meta]
    max_cols = [m.max_col for m in tui._last_frame_meta]
    extracted = extract_selected_text(
        tui._last_frame_plain,
        sel,
        cols,
        row_min_cols=min_cols,
        row_max_cols=max_cols,
    )
    if extracted:
        tui._clipboard_fn(extracted)
        tui._hint_notice = f"Copied {len(extracted)} chars"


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

    if not alt_held and _handle_meta_click(tui, row, col, now):
        return True
    if not alt_held and tui._click_count in (2, 3):
        return _handle_multi_click(tui, row, col)

    tui._selection = Selection(row, col, row, col, rectangular=alt_held)
    tui._selecting = True
    return True


def _handle_drag(tui: InlineTUI, row: int, col: int, alt_held: bool) -> bool:
    if not tui._selecting or tui._selection is None:
        return False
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
    copy_selection(tui, sel)
    return True


def handle_mouse(tui: InlineTUI, seq: str) -> bool:
    """Handle an SGR mouse escape sequence and return whether UI state changed."""
    parsed = parse_sgr_mouse(seq)
    if parsed is None:
        return False
    action, row, col, alt_held = parsed
    if action in ("wheel_up", "wheel_down"):
        return _handle_wheel(tui, action, row)
    if action == "press":
        return _handle_press(tui, row, col, alt_held)
    if action == "drag":
        return _handle_drag(tui, row, col, alt_held)
    if action == "release":
        return _handle_release(tui, row, col)
    return False
