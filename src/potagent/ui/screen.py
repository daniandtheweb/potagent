"""Full-window ANSI screen compositor with bottom anchoring and selection."""

from __future__ import annotations

from dataclasses import dataclass, replace

from potagent.ui.ansi import CHAT_LEFT_PAD, display_width, overlay_cells, strip_ansi
from potagent.ui.selection import RowMeta, Selection, apply_selection_to_line

SHOW_CURSOR = "\033[?25h"
HIDE_CURSOR = "\033[?25l"


@dataclass(frozen=True, slots=True)
class Overlay:
    """
    A box drawn over the chat, such as an info panel or a picker. top and
    left are its 0-based screen position, and metas use the box's own
    columns. cursor is a (row, col) in the box, with a 0-based row and a
    1-based column like the footer's; None hides the cursor, so all the
    attention is on the box. keep_cursor leaves the cursor in the footer
    instead, for rows such as the slash-command menu that help the prompt
    rather than take the keys.
    """

    lines: list[str]
    metas: list[RowMeta]
    top: int
    left: int
    cursor: tuple[int, int] | None = None
    keep_cursor: bool = False


def place_overlay(
    box_h: int, box_w: int, cols: int, chat_height: int
) -> tuple[int, int]:
    """The (top, left) of a box centred in the chat area above the footer."""
    top = max(0, (chat_height - box_h) // 2)
    left = max(0, (cols - box_w) // 2)
    return top, left


def _shift_meta(meta: RowMeta, left: int) -> RowMeta:
    """A box row's meta moved from box columns to screen columns."""

    def shift(span: tuple[int, int] | None) -> tuple[int, int] | None:
        return None if span is None else (span[0] + left, span[1] + left)

    return replace(
        meta,
        min_col=meta.min_col + left,
        max_col=None if meta.max_col is None else meta.max_col + left,
        copy_span=shift(meta.copy_span),
        tool_toggle_span=shift(meta.tool_toggle_span),
        todo_toggle_span=shift(meta.todo_toggle_span),
    )


def _draw_overlay(
    frame_rows: list[str],
    frame_meta: list[RowMeta],
    overlay: Overlay,
    chat_height: int,
    cols: int,
) -> None:
    """
    Draw the overlay over the chat rows of a frame. Rows that would fall on
    the footer are left out, so the footer always stays in view.
    """
    for i, (line, meta) in enumerate(zip(overlay.lines, overlay.metas, strict=True)):
        row = overlay.top + i
        if 0 <= row < chat_height:
            frame_rows[row] = overlay_cells(frame_rows[row], overlay.left, line, cols)
            frame_meta[row] = _shift_meta(meta, overlay.left)


def render_full_screen(
    chat_lines: list[str],
    bottom_lines: list[str],
    *,
    bottom_cursor_row: int,
    bottom_cursor_col: int,
    cols: int,
    rows: int,
    scroll_offset: int = 0,
    selection: Selection | None = None,
    chat_meta: list[RowMeta] | None = None,
    bottom_meta: list[RowMeta] | None = None,
    overlay: Overlay | None = None,
) -> tuple[str, int, list[str], list[RowMeta]]:
    """
    Compose a full-screen frame with bottom_lines anchored at the bottom,
    and the overlay, if any, drawn over the chat.
    """
    safe_rows = max(1, rows)
    safe_cols = max(1, cols)
    source_meta = (
        chat_meta if chat_meta is not None else [RowMeta() for _ in chat_lines]
    )
    source_bottom_meta = (
        bottom_meta if bottom_meta is not None else [RowMeta() for _ in bottom_lines]
    )

    if len(bottom_lines) > safe_rows:
        visible_bottom = bottom_lines[-safe_rows:]
        visible_bottom_meta = source_bottom_meta[-safe_rows:]
        c_row_offset = max(0, bottom_cursor_row - (len(bottom_lines) - safe_rows))
    else:
        visible_bottom = bottom_lines
        visible_bottom_meta = source_bottom_meta
        c_row_offset = bottom_cursor_row

    chat_height = max(0, safe_rows - len(visible_bottom))
    max_scroll = max(0, len(chat_lines) - chat_height)
    offset = max(0, min(scroll_offset, max_scroll))

    if chat_height == 0:
        visible_chat: list[str] = []
        visible_meta: list[RowMeta] = []
    elif len(chat_lines) <= chat_height:
        pad_n = chat_height - len(chat_lines)
        visible_chat = chat_lines + [""] * pad_n
        empty_meta = RowMeta(min_col=CHAT_LEFT_PAD if chat_meta is not None else 0)
        visible_meta = source_meta + [empty_meta] * pad_n
    else:
        end = len(chat_lines) - offset
        start = max(0, end - chat_height)
        visible_chat = chat_lines[start:end]
        visible_meta = source_meta[start:end]

    frame_rows = visible_chat + visible_bottom
    frame_meta = visible_meta + visible_bottom_meta
    if overlay is not None:
        _draw_overlay(frame_rows, frame_meta, overlay, chat_height, safe_cols)
    plain_rows = [strip_ansi(r) for r in frame_rows]

    rendered_rows: list[str] = []
    for row_idx, line in enumerate(frame_rows):
        if selection is not None:
            span = selection.row_span(row_idx, safe_cols)
            if span is not None:
                meta_row = frame_meta[row_idx]
                lo_col = max(span[0], meta_row.min_col)
                hi_col = (
                    span[1]
                    if meta_row.max_col is None
                    else min(span[1], meta_row.max_col)
                )
                if lo_col <= hi_col:
                    line = apply_selection_to_line(line, safe_cols, lo_col, hi_col)
        # Avoid \033[K at column == safe_cols, which would erase the right border.
        if display_width(line) < safe_cols:
            rendered_rows.append(f"{line}\033[K")
        else:
            rendered_rows.append(line)

    cur_row = chat_height + c_row_offset + 1
    cur_col = bottom_cursor_col
    cursor_shown = SHOW_CURSOR
    if overlay is not None and not overlay.keep_cursor:
        if overlay.cursor is not None:
            cur_row = overlay.top + overlay.cursor[0] + 1
            cur_col = overlay.left + overlay.cursor[1]
        else:
            cursor_shown = HIDE_CURSOR
    abs_row = max(1, min(safe_rows, cur_row))
    abs_col = max(1, min(safe_cols, cur_col))
    body = "\n".join(rendered_rows)
    frame = f"\033[?2026h\033[H{body}{cursor_shown}\033[{abs_row};{abs_col}H\033[?2026l"
    return frame, offset, plain_rows, frame_meta
