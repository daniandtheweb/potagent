"""Full-window ANSI screen compositor with bottom anchoring and selection."""

from __future__ import annotations

from potagent.ui.ansi import CHAT_LEFT_PAD, display_width, strip_ansi
from potagent.ui.selection import RowMeta, Selection, apply_selection_to_line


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
) -> tuple[str, int, int, list[str], list[RowMeta]]:
    """Compose a full-screen frame with bottom_lines anchored at the bottom."""
    safe_rows = max(1, rows)
    safe_cols = max(1, cols)
    source_meta = (
        chat_meta if chat_meta is not None else [RowMeta() for _ in chat_lines]
    )

    if len(bottom_lines) > safe_rows:
        visible_bottom = bottom_lines[-safe_rows:]
        c_row_offset = max(0, bottom_cursor_row - (len(bottom_lines) - safe_rows))
    else:
        visible_bottom = bottom_lines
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
    frame_meta = visible_meta + [RowMeta() for _ in visible_bottom]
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

    abs_row = max(1, min(safe_rows, chat_height + c_row_offset + 1))
    abs_col = max(1, min(safe_cols, bottom_cursor_col))
    body = "\n".join(rendered_rows)
    frame = f"\033[?2026h\033[H{body}\033[{abs_row};{abs_col}H\033[?2026l"
    return frame, offset, max_scroll, plain_rows, frame_meta
