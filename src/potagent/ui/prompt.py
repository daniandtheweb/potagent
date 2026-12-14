"""Prompt editor buffer, context meter, workspace status, and prompt box renderer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from potagent.images import image_label
from potagent.ui.ansi import (
    BOLD,
    CYAN,
    DIM,
    GRAY,
    GREEN,
    RED,
    RESET,
    YELLOW,
    display_width,
    format_compact_tokens,
    iter_cells,
    pad_display,
    truncate_display,
)


@dataclass(frozen=True, slots=True)
class CompletionItem:
    """Single completion suggestion with insert text, label, and preview detail."""

    insert_text: str
    label: str
    detail: str


PROMPT_TAB_WIDTH = 4

# An attached image sits in the prompt text as one private-use character
# (plane 16, which no keyboard or font produces), so the cursor, Backspace
# and word wrapping all treat "[Image #1]" as a single object.
_IMAGE_CHIP_BASE = 0x100000
_IMAGE_CHIP_LAST = 0x10FFFD


def image_chip(number: int) -> str:
    """The prompt character that stands for attached image number."""
    if not 0 < number <= _IMAGE_CHIP_LAST - _IMAGE_CHIP_BASE:
        raise ValueError(f"Image number out of range: {number}")
    return chr(_IMAGE_CHIP_BASE + number)


def _is_image_chip(ch: str) -> bool:
    return _IMAGE_CHIP_BASE <= ord(ch) <= _IMAGE_CHIP_LAST


def split_image_chips(text: str) -> list[str | int]:
    """Prompt text cut at its image chips: runs of text and image numbers."""
    parts: list[str | int] = []
    run: list[str] = []
    for ch in text:
        if not _is_image_chip(ch):
            run.append(ch)
            continue
        if run:
            parts.append("".join(run))
            run = []
        parts.append(ord(ch) - _IMAGE_CHIP_BASE)
    if run:
        parts.append("".join(run))
    return parts


def expand_image_chips(text: str) -> str:
    """Prompt text with each image chip written out as its label."""
    return "".join(
        part if isinstance(part, str) else image_label(part)
        for part in split_image_chips(text)
    )


def _cell_widths(text: str) -> list[int]:
    """Width of each prompt character; a tab is a fixed block of cells.

    A fixed width (not tab stops) keeps wrapping, the cursor column and the
    rendered row in agreement without tracking the column of every tab. An
    image chip is as wide as its label.
    """
    widths: list[int] = []
    for ch, width in iter_cells(text):
        if ch == "\t":
            widths.append(PROMPT_TAB_WIDTH)
        elif _is_image_chip(ch):
            widths.append(len(image_label(ord(ch) - _IMAGE_CHIP_BASE)))
        else:
            widths.append(width)
    return widths


def sanitize_prompt_text(value: str) -> str:
    """Normalize text entering the prompt so every character has a known width.

    Line endings become LF and tabs are kept (they are sent to the model as
    typed and drawn as a fixed-width gap); other control characters such as
    ESC, NUL or BEL from a paste are dropped. So are the characters that
    stand for image chips: only an attached image may put one in the prompt.
    """
    clean = value.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(
        ch
        for ch in clean
        if ch in "\n\t"
        or not (ord(ch) < 32 or 0x7F <= ord(ch) <= 0x9F or _is_image_chip(ch))
    )


@dataclass
class PromptBuffer:
    """Editable multiline prompt buffer with cursor and command history."""

    text: str = ""
    cursor: int = 0
    history: list[str] = field(default_factory=list)
    history_index: int | None = None
    _saved_draft: str = ""

    def insert(self, value: str) -> None:
        clean = sanitize_prompt_text(value)
        self.text = self.text[: self.cursor] + clean + self.text[self.cursor :]
        self.cursor += len(clean)
        self.history_index = None

    def insert_image(self, number: int) -> None:
        """Put the chip of an attached image at the cursor."""
        chip = image_chip(number)
        self.text = self.text[: self.cursor] + chip + self.text[self.cursor :]
        self.cursor += 1
        self.history_index = None

    def backspace(self) -> None:
        if self.cursor <= 0:
            return
        self.text = self.text[: self.cursor - 1] + self.text[self.cursor :]
        self.cursor -= 1
        self.history_index = None

    def delete(self) -> None:
        if self.cursor >= len(self.text):
            return
        self.text = self.text[: self.cursor] + self.text[self.cursor + 1 :]
        self.history_index = None

    def move_left(self) -> None:
        if self.cursor > 0:
            self.cursor -= 1

    def move_right(self) -> None:
        if self.cursor < len(self.text):
            self.cursor += 1

    def move_home(self) -> None:
        line_start = self.text.rfind("\n", 0, self.cursor) + 1
        self.cursor = line_start

    def move_end(self) -> None:
        line_end = self.text.find("\n", self.cursor)
        self.cursor = len(self.text) if line_end == -1 else line_end

    def clear(self) -> None:
        self.text = ""
        self.cursor = 0
        self.history_index = None

    def delete_word(self) -> None:
        if self.cursor <= 0:
            return
        idx = self.cursor
        while idx > 0 and self.text[idx - 1].isspace():
            idx -= 1
        while idx > 0 and not self.text[idx - 1].isspace():
            idx -= 1
        self.text = self.text[:idx] + self.text[self.cursor :]
        self.cursor = idx
        self.history_index = None

    def push_history(self, entry: str) -> None:
        if entry and (not self.history or self.history[-1] != entry):
            self.history.append(entry)
        self.history_index = None
        self._saved_draft = ""

    def history_prev(self) -> None:
        if not self.history:
            return
        if self.history_index is None:
            self._saved_draft = self.text
            self.history_index = len(self.history) - 1
        elif self.history_index > 0:
            self.history_index -= 1
        self.text = self.history[self.history_index]
        self.cursor = len(self.text)

    def history_next(self) -> None:
        if self.history_index is None:
            return
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            self.text = self.history[self.history_index]
        else:
            self.history_index = None
            self.text = self._saved_draft
        self.cursor = len(self.text)

    def wrap_lines(self, max_width: int) -> tuple[list[str], int, int]:
        """Wrap text at word boundaries and return (rows, cursor_row, cursor_col)."""
        limit = max(1, max_width)
        logical_lines = self.text.split("\n")

        before = self.text[: self.cursor]
        c_log_row = before.count("\n")
        last_nl = before.rfind("\n")
        c_log_col = len(before) if last_nl == -1 else len(before) - last_nl - 1

        rows: list[str] = []
        cursor_row = 0
        cursor_col = 0

        for l_idx, line in enumerate(logical_lines):
            wrapped = _wrap_prompt_logical_line(line, limit)
            for sub_idx, (row_text, r_start, r_end) in enumerate(wrapped):
                is_last_sub = sub_idx == len(wrapped) - 1
                if l_idx == c_log_row and (
                    r_start <= c_log_col < r_end or (is_last_sub and c_log_col == r_end)
                ):
                    cursor_row = len(rows)
                    cursor_col = sum(_cell_widths(row_text[: c_log_col - r_start]))
                rows.append(row_text)

        return rows or [""], cursor_row, cursor_col


def _hard_break_token(
    token: str,
    token_start: int,
    limit: int,
    out: list[tuple[str, int, int]],
) -> tuple[list[str], int, int]:
    cur_chars: list[str] = []
    cur_w = 0
    row_start = token_start
    for offset, (ch, cw) in enumerate(zip(token, _cell_widths(token), strict=True)):
        if cur_chars and cur_w + cw > limit:
            out.append(("".join(cur_chars), row_start, token_start + offset))
            cur_chars = []
            cur_w = 0
            row_start = token_start + offset
        cur_chars.append(ch)
        cur_w += cw
    return cur_chars, cur_w, row_start


def _wrap_prompt_logical_line(line: str, limit: int) -> list[tuple[str, int, int]]:
    if not line:
        return [("", 0, 0)]

    out: list[tuple[str, int, int]] = []
    cur_parts: list[str] = []
    cur_w = 0
    row_start = 0

    for match in re.finditer(r"\S+|\s+", line):
        tok = match.group(0)
        tok_start = match.start()
        tok_w = sum(_cell_widths(tok))

        if cur_parts and cur_w + tok_w <= limit:
            cur_parts.append(tok)
            cur_w += tok_w
            continue

        if cur_parts and tok.isspace():
            # Whitespace at a wrap point hangs off the end of the row: the
            # part that fits is shown, the rest is absorbed, so the next word
            # starts flush left instead of inheriting a leading space.
            for ch, cw in zip(tok, _cell_widths(tok), strict=True):
                if cur_w + cw > limit:
                    break
                cur_parts.append(ch)
                cur_w += cw
            out.append(("".join(cur_parts), row_start, match.end()))
            cur_parts = []
            cur_w = 0
            row_start = match.end()
            if match.end() == len(line):
                # Trailing wrap space: give the cursor an empty row to sit on.
                out.append(("", len(line), len(line)))
            continue

        if cur_parts:
            out.append(("".join(cur_parts), row_start, tok_start))
            cur_parts = []
            cur_w = 0
            row_start = tok_start

        if tok_w <= limit:
            cur_parts = [tok]
            cur_w = tok_w
        else:
            cur_parts, cur_w, row_start = _hard_break_token(tok, tok_start, limit, out)

    if cur_parts:
        out.append(("".join(cur_parts), row_start, len(line)))
    return out or [("", 0, 0)]


@dataclass(frozen=True, slots=True)
class PromptFooter:
    """Structured bottom bar sections: working dir/git, model/settings, context."""

    workspace: Path | None = None
    is_git_repo: bool = False
    git_branch: str | None = None
    git_detached: bool = False
    model_section: str = ""
    perf_section: str = ""
    used_tokens: int = 0
    n_ctx: int | None = None
    compact_threshold: float = 0.80
    notice: str = ""


def render_context_bar(
    used_tokens: int,
    n_ctx: int | None,
    *,
    bar_width: int = 10,
    compact: bool = False,
    threshold: float = 0.80,
    use_color: bool = True,
) -> str:
    """Render a compact context usage meter with progress bar, %, and tokens."""
    safe_used = max(0, used_tokens)
    if n_ctx is None or n_ctx <= 0:
        if safe_used > 0:
            if use_color:
                return f"{DIM}ctx{RESET} {YELLOW}{safe_used:,} tok{RESET}"
            return f"ctx {safe_used:,} tok"
        return f"{DIM}ctx —{RESET}" if use_color else "ctx —"

    ratio = safe_used / n_ctx
    clamped = max(0.0, min(1.0, ratio))
    pct = round(ratio * 100)
    width = max(4, bar_width)
    filled = max(0, min(width, round(clamped * width)))
    empty = width - filled

    if compact:
        tok_txt = f"{format_compact_tokens(safe_used)}/{format_compact_tokens(n_ctx)}"
    else:
        tok_txt = f"{safe_used:,}/{n_ctx:,}"

    warn_yellow = min(0.60, threshold * 0.75)
    if safe_used == 0:
        state_c = DIM
    elif ratio >= threshold:
        state_c = RED
    elif ratio >= warn_yellow:
        state_c = YELLOW
    else:
        state_c = GREEN

    if use_color:
        filled_s = f"{state_c}{'█' * filled}{RESET}" if filled else ""
        empty_s = f"{GRAY}{'░' * empty}{RESET}" if empty else ""
        tok_c = RED if ratio >= threshold else DIM
        return (
            f"{DIM}ctx{RESET} {filled_s}{empty_s} "
            f"{state_c}{pct}%{RESET} {GRAY}•{RESET} {tok_c}{tok_txt}{RESET}"
        )
    return f"ctx {'█' * filled}{'░' * empty} {pct}% • {tok_txt}"


def _shorten_path_left(path: Path, max_width: int) -> str:
    if max_width <= 0:
        return ""
    full_str = str(path)
    try:
        home = Path.home().resolve()
        resolved = path.resolve()
        if resolved == home:
            full_str = "~"
        else:
            rel = resolved.relative_to(home)
            full_str = f"~/{rel.as_posix()}"
    except (OSError, RuntimeError, ValueError):
        pass

    if display_width(full_str) <= max_width:
        return full_str

    parts = [p for p in Path(full_str).parts if p not in ("", "/")]
    for keep in range(len(parts) - 1, 0, -1):
        cand = f"…/{'/'.join(parts[-keep:])}"
        if display_width(cand) <= max_width:
            return cand

    name = path.name or full_str
    if display_width(name) <= max_width:
        return name
    return truncate_display(name, max_width)


def format_workspace_status(
    workspace: Path | None,
    *,
    is_git_repo: bool = False,
    git_branch: str | None = None,
    git_detached: bool = False,
    max_width: int = 60,
    use_color: bool = True,
) -> str:
    """Format working directory and optional git branch badge within max_width."""
    if max_width <= 0:
        return ""

    if not is_git_repo:
        return _shorten_path_left(workspace, max_width) if workspace is not None else ""

    if git_detached and git_branch:
        raw_badge = f"(git:@{git_branch})"
        badge_color = YELLOW
    elif git_branch:
        raw_badge = f"(git:{git_branch})"
        badge_color = GREEN
    else:
        raw_badge = "(git)"
        badge_color = GREEN

    if workspace is None:
        badge_fit = truncate_display(raw_badge, max_width)
        return f"{badge_color}{badge_fit}{RESET}" if use_color else badge_fit

    basename = workspace.name or str(workspace)
    min_path_w = min(display_width(basename), max(4, max_width // 3))
    if display_width(raw_badge) + 1 + min_path_w <= max_width:
        badge_plain = raw_badge
        path_budget = max_width - display_width(badge_plain) - 1
        path_str = _shorten_path_left(workspace, path_budget)
    else:
        path_str = _shorten_path_left(workspace, min_path_w)
        badge_budget = max(0, max_width - display_width(path_str) - 1)
        if badge_budget >= 7 and git_branch:
            prefix = "(git:@" if git_detached else "(git:"
            inner_budget = badge_budget - len(prefix) - 1
            badge_plain = f"{prefix}{truncate_display(git_branch, inner_budget)})"
        elif badge_budget >= 5:
            badge_plain = truncate_display(raw_badge, badge_budget)
        else:
            badge_plain = ""

    badge_styled = (
        f"{badge_color}{badge_plain}{RESET}"
        if (use_color and badge_plain)
        else badge_plain
    )
    return f"{path_str} {badge_styled}" if badge_styled else path_str


def _render_completion_lines(
    completions: list[CompletionItem],
    *,
    completion_idx: int,
    box_w: int,
    max_completion_rows: int,
    use_color: bool,
) -> list[str]:
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""
    sel = max(0, min(completion_idx, len(completions) - 1))
    if len(completions) > max_completion_rows:
        half = max_completion_rows // 2
        c_start = max(0, min(sel - half, len(completions) - max_completion_rows))
        c_end = c_start + max_completion_rows
    else:
        c_start, c_end = 0, len(completions)

    vis_items = completions[c_start:c_end]
    max_lbl = max((display_width(c.label) for c in vis_items), default=8)
    label_w = min(max_lbl, max(12, box_w // 2))
    det_max = max(0, box_w - 4 - label_w - 2)

    out: list[str] = []
    for idx in range(c_start, c_end):
        item = completions[idx]
        lbl_pad = pad_display(truncate_display(item.label, label_w), label_w)
        det = truncate_display(item.detail, det_max)
        if idx == sel:
            if use_color:
                preview = f" {CYAN}>{rst} {CYAN}{BOLD}{lbl_pad}{rst}  {det}"
            else:
                preview = f" > {lbl_pad}  {det}"
        else:
            preview = f"   {dim_c}{lbl_pad}  {det}{rst}"
        out.append(preview)
    return out


def _style_prompt_row(raw_row: str, *, use_color: bool) -> str:
    """A prompt row as drawn: tabs as gaps, image chips as colored labels."""
    out: list[str] = []
    for part in split_image_chips(raw_row):
        if isinstance(part, str):
            out.append(part.replace("\t", " " * PROMPT_TAB_WIDTH))
        elif use_color:
            out.append(f"{CYAN}{image_label(part)}{RESET}")
        else:
            out.append(image_label(part))
    return "".join(out)


def render_prompt_block(
    buf: PromptBuffer,
    *,
    width: int,
    footer: PromptFooter | None = None,
    max_visible_rows: int = 6,
    use_color: bool = True,
    completions: list[CompletionItem] | None = None,
    completion_idx: int = 0,
    ghost_text: str = "",
    max_completion_rows: int = 6,
) -> tuple[list[str], int, int]:
    """Render completion menu (above), boxed prompt, and divided footer."""
    active_footer = footer or PromptFooter()
    box_w = max(20, width)
    inner_w = box_w - 4
    text_w = max(1, inner_w - 1)

    all_rows, c_row, c_col = buf.wrap_lines(text_w)
    if len(all_rows) > max_visible_rows:
        max_start = len(all_rows) - max_visible_rows
        start = max(0, min(c_row - max_visible_rows + 1, max_start))
        visible = all_rows[start : start + max_visible_rows]
        vis_c_row = c_row - start
    else:
        visible = all_rows
        vis_c_row = c_row

    border_c = GRAY if use_color else ""
    title_c = f"{CYAN}{BOLD}" if use_color else ""
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""

    title = " Prompt "
    max_notice_w = max(0, box_w - 4 - len(title) - 3)
    if active_footer.notice and max_notice_w >= 4:
        notice_vis = f" {truncate_display(active_footer.notice, max_notice_w)} "
        fill = max(0, box_w - 4 - len(title) - display_width(notice_vis))
        top = (
            f"{border_c}╭─{rst}{title_c}{title}{rst}"
            f"{border_c}{'─' * fill}{rst}{dim_c}{notice_vis}{rst}"
            f"{border_c}─╮{rst}"
        )
    else:
        fill = max(0, box_w - 3 - len(title))
        top = f"{border_c}╭─{rst}{title_c}{title}{rst}{border_c}{'─' * fill}╮{rst}"
    bottom = f"{border_c}╰{'─' * (box_w - 2)}╯{rst}"

    completion_lines = (
        _render_completion_lines(
            completions,
            completion_idx=completion_idx,
            box_w=box_w,
            max_completion_rows=max_completion_rows,
            use_color=use_color,
        )
        if completions
        else []
    )
    lines = [*completion_lines, top]
    for r_idx, raw_row in enumerate(visible):
        row = expand_image_chips(raw_row).replace("\t", " " * PROMPT_TAB_WIDTH)
        row_display = _style_prompt_row(raw_row, use_color=use_color)
        if (
            ghost_text
            and r_idx == vis_c_row
            and len(visible) == 1
            and c_col == display_width(row)
        ):
            avail = max(0, inner_w - display_width(row))
            g_vis = truncate_display(ghost_text, avail, suffix="")
            if g_vis:
                row_display = f"{row_display}{dim_c}{g_vis}{rst}"
        padded = pad_display(row_display, inner_w)
        lines.append(f"{border_c}│{rst} {padded} {border_c}│{rst}")
    lines.append(bottom)

    if box_w >= 88:
        bar_w, compact_ctx = 10, False
    elif box_w >= 64:
        bar_w, compact_ctx = 8, True
    else:
        bar_w, compact_ctx = 6, True

    ctx_str = render_context_bar(
        active_footer.used_tokens,
        active_footer.n_ctx,
        bar_width=bar_w,
        compact=compact_ctx,
        threshold=active_footer.compact_threshold,
        use_color=use_color,
    )
    perf_str = active_footer.perf_section
    usable = max(16, box_w - 2)
    sep_w = 3
    max_right = max(12, min(usable - 10, (usable - sep_w) * 48 // 100))
    r1 = truncate_display(ctx_str, max_right)
    r2 = truncate_display(perf_str, max_right) if perf_str else ""
    right_w = max(display_width(r1), display_width(r2))
    left_w = max(4, usable - sep_w - right_w)
    sep_s = f"{border_c}│{rst}" if use_color else "│"

    l1 = format_workspace_status(
        active_footer.workspace,
        is_git_repo=active_footer.is_git_repo,
        git_branch=active_footer.git_branch,
        git_detached=active_footer.git_detached,
        max_width=left_w,
        use_color=use_color,
    )
    lines.append(f" {pad_display(l1, left_w)} {sep_s} {r1}")

    if r2:
        l2 = truncate_display(active_footer.model_section, left_w)
        lines.append(f" {pad_display(l2, left_w)} {sep_s} {r2}")
    else:
        l2 = truncate_display(active_footer.model_section, usable)
        lines.append(f" {l2}")

    cursor_row_in_block = len(completion_lines) + 1 + vis_c_row
    cursor_col_1based = min(box_w - 2, 3 + c_col)
    return lines, cursor_row_in_block, cursor_col_1based
