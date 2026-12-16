"""Screen text selection, word/line hit-testing, and reverse-video highlighting."""

from __future__ import annotations

from dataclasses import dataclass, replace

from potagent.ui.ansi import _TOKEN_RE, REV_OFF, REV_ON, iter_cells


@dataclass(frozen=True, slots=True)
class Selection:
    """0-based screen coordinate selection supporting stream and box modes."""

    start_row: int
    start_col: int
    end_row: int
    end_col: int
    rectangular: bool = False

    def normalized(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return ((r1, c1), (r2, c2)) ordered top-to-bottom, left-to-right."""
        p1 = (self.start_row, self.start_col)
        p2 = (self.end_row, self.end_col)
        return (p1, p2) if p1 <= p2 else (p2, p1)

    def row_span(self, row: int, cols: int) -> tuple[int, int] | None:
        """Return inclusive (lo_col, hi_col) on row, or None if not selected."""
        if cols <= 0:
            return None
        if self.rectangular:
            lo_r = min(self.start_row, self.end_row)
            hi_r = max(self.start_row, self.end_row)
            if not (lo_r <= row <= hi_r):
                return None
            lo_c = max(0, min(self.start_col, self.end_col))
            hi_c = min(cols - 1, max(self.start_col, self.end_col))
            return (lo_c, hi_c) if lo_c <= hi_c else None

        (r1, c1), (r2, c2) = self.normalized()
        if row < r1 or row > r2:
            return None
        if r1 == r2:
            return (max(0, c1), min(cols - 1, c2))
        if row == r1:
            return (max(0, c1), cols - 1)
        if row == r2:
            return (0, min(cols - 1, c2))
        return (0, cols - 1)


@dataclass(frozen=True, slots=True)
class RowMeta:
    """Per-row metadata for gutter, thinking, and scrollable/toggleable blocks."""

    min_col: int = 0
    max_col: int | None = None
    thinking_id: int | None = None
    code_block_id: str | None = None
    copy_span: tuple[int, int] | None = None
    tool_toggle_span: tuple[int, int] | None = None
    todo_toggle_span: tuple[int, int] | None = None


def clip_selection_start(sel: Selection, last_row: int, cols: int) -> Selection:
    """
    The part of a selection that is on screen, when its start was scrolled
    past the first or the last row: it then runs to the edge of that row.
    """
    if sel.start_row > last_row:
        row, col = last_row, cols - 1
    elif sel.start_row < 0:
        row, col = 0, 0
    else:
        return sel
    if sel.rectangular:
        col = sel.start_col
    return replace(sel, start_row=row, start_col=col)


def slice_display_cols(plain_line: str, lo_col: int, hi_col: int) -> str:
    """Extract characters from plain_line overlapping display columns [lo, hi].

    Zero-width characters (combining marks, variation selectors) belong to
    the cell before them and are kept or dropped together with it.
    """
    out: list[str] = []
    cur = 0
    # Marks before any base character sit at column 0.
    keep_marks = lo_col <= 0 <= hi_col
    for ch, w in iter_cells(plain_line):
        if w == 0:
            if keep_marks:
                out.append(ch)
            continue
        if cur > hi_col:
            break
        keep_marks = cur + w - 1 >= lo_col
        if keep_marks:
            out.append(ch)
        cur += w
    return "".join(out)


def extract_selected_text(
    plain_rows: list[str],
    selection: Selection,
    cols: int,
    *,
    row_min_cols: list[int] | None = None,
    row_max_cols: list[int | None] | None = None,
) -> str:
    """Extract selected text across plain screen rows."""
    lines: list[str] = []
    for row_idx, plain in enumerate(plain_rows):
        span = selection.row_span(row_idx, cols)
        if span is None:
            continue
        lo_col, hi_col = span
        if row_min_cols is not None and row_idx < len(row_min_cols):
            lo_col = max(lo_col, row_min_cols[row_idx])
        if (
            row_max_cols is not None
            and row_idx < len(row_max_cols)
            and row_max_cols[row_idx] is not None
        ):
            hi_col = min(hi_col, row_max_cols[row_idx])
        if lo_col > hi_col:
            continue
        lines.append(slice_display_cols(plain, lo_col, hi_col).rstrip())
    return "\n".join(lines).strip("\n")


def find_word_span(
    plain_line: str,
    col: int,
    *,
    min_col: int = 0,
) -> tuple[int, int] | None:
    """Return inclusive (lo_col, hi_col) of the word at display column col."""
    cells: list[tuple[int, int, str]] = []
    cur_col = 0
    for ch, w in iter_cells(plain_line):
        if w <= 0:
            continue
        cells.append((cur_col, cur_col + w - 1, ch))
        cur_col += w

    hit = next(
        (i for i, (c0, c1, _ch) in enumerate(cells) if c0 <= col <= c1),
        None,
    )
    if hit is None or cells[hit][0] < min_col:
        return None

    clicked_ch = cells[hit][2]
    if clicked_ch.isspace():
        return None

    is_word = clicked_ch.isalnum() or clicked_ch == "_"
    lo = hit
    while lo > 0 and cells[lo - 1][0] >= min_col:
        prev_ch = cells[lo - 1][2]
        if prev_ch.isspace() or (prev_ch.isalnum() or prev_ch == "_") != is_word:
            break
        lo -= 1

    hi = hit
    while hi + 1 < len(cells):
        next_ch = cells[hi + 1][2]
        if next_ch.isspace() or (next_ch.isalnum() or next_ch == "_") != is_word:
            break
        hi += 1

    return (cells[lo][0], cells[hi][1])


def find_line_selection(
    plain_line: str,
    row: int,
    cols: int,
    *,
    min_col: int = 0,
    max_col: int | None = None,
) -> Selection | None:
    """Return a Selection covering the full line at row (excluding left gutter)."""
    hi_col = cols - 1 if max_col is None else min(cols - 1, max_col)
    if hi_col < min_col:
        return None
    if not slice_display_cols(plain_line, min_col, hi_col).strip():
        return None
    return Selection(row, min_col, row, hi_col)


def apply_selection_to_line(
    line: str,
    cols: int,
    lo_col: int,
    hi_col: int,
) -> str:
    """Highlight inclusive display columns [lo_col, hi_col] with reverse video."""
    lo = max(0, lo_col)
    hi = min(cols - 1, hi_col)
    if lo > hi:
        return line

    out: list[str] = []
    cur_col = 0
    in_sel = False

    for token in _TOKEN_RE.split(line):
        if not token:
            continue
        if token.startswith("\x1b["):
            out.append(token)
            if in_sel and token in ("\x1b[0m", "\x1b[m"):
                out.append(REV_ON)
            continue

        for ch, w in iter_cells(token):
            if not in_sel and w > 0 and cur_col + w > lo and cur_col <= hi:
                out.append(REV_ON)
                in_sel = True
            out.append(ch)
            cur_col += w
            if in_sel and cur_col > hi:
                out.append(REV_OFF)
                in_sel = False

    if cur_col <= hi:
        while cur_col <= hi:
            if not in_sel and cur_col >= lo:
                out.append(REV_ON)
                in_sel = True
            out.append(" ")
            cur_col += 1
        if in_sel:
            out.append(REV_OFF)
            in_sel = False
    elif in_sel:
        out.append(REV_OFF)

    return "".join(out)
