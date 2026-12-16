"""The footer: the area under the chat, drawn top to bottom as the todo
list, the prompt box and the status bar; and the slash-command menu, which
is drawn over the chat just above the prompt box."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from potagent.images import image_label
from potagent.paths import GitInfo
from potagent.tools.spec import TodoItem
from potagent.ui.ansi import (
    BOLD,
    CYAN,
    DIM,
    GRAY,
    GREEN,
    RED,
    RESET,
    USER_MARKER,
    YELLOW,
    display_width,
    format_compact_tokens,
    pad_display,
    truncate_display,
)
from potagent.ui.box import box_bottom, box_top
from potagent.ui.prompt import PROMPT_TAB_WIDTH, PromptBuffer, split_image_chips
from potagent.ui.selection import RowMeta


@dataclass(frozen=True, slots=True)
class CompletionItem:
    """Single completion suggestion with insert text, label, and preview detail."""

    insert_text: str
    label: str
    detail: str


@dataclass(frozen=True, slots=True)
class StatusBar:
    """What the status bar shows: workspace and git, model and settings,
    context use and generation speed."""

    workspace: Path | None = None
    git: GitInfo = field(default_factory=GitInfo)
    model_section: str = ""
    perf_section: str = ""
    used_tokens: int = 0
    n_ctx: int | None = None
    compact_threshold: float = 0.80


def _render_collapsed_todo_row(
    todos: Sequence[TodoItem],
    *,
    box_w: int,
    done_n: int,
    spinner_char: str,
    active: bool,
    use_color: bool,
) -> str:
    """Render the collapsed single-line compact todo bar."""
    border_c = GRAY if use_color else ""
    title_c = f"{CYAN}{BOLD}" if use_color else ""
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""

    chev_styled = f"{border_c}▸{rst}" if use_color else "▸"
    header_fit = truncate_display(
        f"Tasks ({done_n}/{len(todos)} done)", max(1, box_w - 3)
    )
    prefix_plain = f" ▸ {header_fit}"
    prefix_styled = f" {chev_styled} {title_c}{header_fit}{rst}"

    summary_item = next(
        (t for t in todos if t.status == "in_progress"),
        next((t for t in todos if t.status == "pending"), None),
    )
    if summary_item is None:
        return prefix_styled

    if summary_item.status == "in_progress":
        glyph = spinner_char if active else "▸"
        icon = f"{CYAN}{glyph}{rst}" if use_color else glyph
        body_style = BOLD
    else:
        glyph = "○"
        icon = f"{dim_c}○{rst}" if use_color else "○"
        body_style = dim_c

    avail = box_w - display_width(prefix_plain) - 4 - display_width(glyph)
    if avail < 4:
        return prefix_styled

    txt = truncate_display(" ".join(summary_item.content.split()), avail)
    body = f"{body_style}{txt}{rst}" if use_color else txt
    sep = f"{dim_c}·{rst}" if use_color else "·"
    return f"{prefix_styled} {sep} {icon} {body}"


def render_todo_list(
    todos: Sequence[TodoItem],
    *,
    width: int,
    max_visible: int = 8,
    spinner_char: str = "⠋",
    active: bool = False,
    use_color: bool = True,
    collapsed: bool = False,
) -> tuple[list[str], list[RowMeta]]:
    """The task checklist at the top of the footer, in a box or compact bar."""
    if not todos:
        return [], []

    box_w = max(20, width)
    inner_w = box_w - 4
    total = len(todos)
    done_n = sum(1 for t in todos if t.status == "done")
    toggle_meta = RowMeta(todo_toggle_span=(0, box_w - 1))

    if collapsed:
        row = _render_collapsed_todo_row(
            todos,
            box_w=box_w,
            done_n=done_n,
            spinner_char=spinner_char,
            active=active,
            use_color=use_color,
        )
        return [row], [toggle_meta]

    cap = max(1, max_visible)

    if total > cap:
        anchor = next(
            (i for i, t in enumerate(todos) if t.status == "in_progress"),
            next(
                (i for i, t in enumerate(todos) if t.status == "pending"),
                total - 1,
            ),
        )
        half = cap // 2
        start = max(0, min(anchor - half, total - cap))
        end = start + cap
        title_inner = f"Tasks ({done_n}/{total} done · {cap}/{total} shown)"
    else:
        start, end = 0, total
        title_inner = f"Tasks ({done_n}/{total} done)"

    border_c = GRAY if use_color else ""
    title_c = f"{CYAN}{BOLD}" if use_color else ""
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""

    title_vis = truncate_display(title_inner, max(4, box_w - 7))
    chev_styled = f"{border_c}▾{rst}" if use_color else "▾"
    top = box_top(
        f" {chev_styled} {title_c}{title_vis}{rst} ",
        box_w,
        use_color=use_color,
    )
    bottom = box_bottom(box_w, use_color=use_color)

    lines = [top]
    text_budget = max(4, inner_w - 2)
    for item in todos[start:end]:
        # Each todo is one row: collapse embedded newlines and tabs.
        txt = truncate_display(" ".join(item.content.split()), text_budget)
        if item.status == "done":
            icon = f"{GREEN}✓{rst}" if use_color else "✓"
            body = f"{dim_c}{txt}{rst}" if use_color else txt
        elif item.status == "in_progress":
            glyph = spinner_char if active else "▸"
            icon = f"{CYAN}{glyph}{rst}" if use_color else glyph
            body = f"{BOLD}{txt}{rst}" if use_color else txt
        elif item.status == "failed":
            icon = f"{RED}✗{rst}" if use_color else "✗"
            body = f"{RED}{txt}{rst}" if use_color else txt
        elif item.status == "skipped":
            icon = f"{GRAY}-{rst}" if use_color else "-"
            body = f"{dim_c}{txt}{rst}" if use_color else txt
        else:
            icon = f"{dim_c}○{rst}" if use_color else "○"
            body = txt
        row_content = f"{icon} {body}"
        lines.append(
            f"{border_c}│{rst} {pad_display(row_content, inner_w)} {border_c}│{rst}"
        )

    lines.append(bottom)
    metas = [toggle_meta, *(RowMeta() for _ in range(len(lines) - 1))]
    return lines, metas


def render_command_menu(
    completions: list[CompletionItem],
    selected: int | None,
    *,
    width: int,
    max_rows: int = 6,
    use_color: bool = True,
) -> list[str]:
    """
    The slash-command menu drawn over the bottom of the chat, just above the
    prompt box: a rule, then one full-width row per item, so no chat text
    shows beside them. The selected item is marked like the user's messages.
    Only max_rows items show, scrolled to keep the selected one in view;
    with none selected, from the top.
    """
    if not completions:
        return []
    box_w = max(1, width)
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""
    sel = -1 if selected is None else selected
    if len(completions) > max_rows:
        half = max_rows // 2
        c_start = max(0, min(sel - half, len(completions) - max_rows))
        c_end = c_start + max_rows
    else:
        c_start, c_end = 0, len(completions)

    vis_items = completions[c_start:c_end]
    max_lbl = max((display_width(c.label) for c in vis_items), default=8)
    label_w = min(max_lbl, max(12, box_w // 2))
    det_max = max(0, box_w - 4 - label_w - 2)

    out = [f"{GRAY}{'─' * box_w}{rst}" if use_color else "─" * box_w]
    for idx in range(c_start, c_end):
        item = completions[idx]
        lbl_pad = pad_display(truncate_display(item.label, label_w), label_w)
        det = truncate_display(item.detail, det_max)
        if idx == sel:
            if use_color:
                marker = f"{BOLD}{CYAN}{USER_MARKER}{rst}"
                preview = f" {marker} {CYAN}{BOLD}{lbl_pad}{rst}  {det}"
            else:
                preview = f" {USER_MARKER} {lbl_pad}  {det}"
        else:
            preview = f"   {dim_c}{lbl_pad}  {det}{rst}"
        out.append(pad_display(preview, box_w))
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


def render_prompt_box(
    buf: PromptBuffer,
    *,
    width: int,
    max_rows: int = 6,
    notice: str = "",
    ghost_text: str = "",
    use_color: bool = True,
) -> tuple[list[str], int, int]:
    """The boxed prompt and where its cursor is: (lines, row, 1-based column).

    Only max_rows rows of text show, scrolled to keep the cursor in view.
    The notice sits in the top border; the ghost text, the rest of the
    highlighted completion, is drawn dimmed after the cursor.
    """
    box_w = max(20, width)
    inner_w = box_w - 4
    text_w = max(1, inner_w - 1)

    all_rows, c_row, c_col = buf.wrap_lines(text_w)
    if len(all_rows) > max_rows:
        max_start = len(all_rows) - max_rows
        start = max(0, min(c_row - max_rows + 1, max_start))
        visible = all_rows[start : start + max_rows]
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
    # A notice too narrow to read is left out.
    label = ""
    if notice and max_notice_w >= 4:
        label = f" {truncate_display(notice, max_notice_w)} "
    top = box_top(f"{title_c}{title}{rst}", box_w, label=label, use_color=use_color)
    bottom = box_bottom(box_w, use_color=use_color)

    lines = [top]
    for raw_row in visible:
        row_display = _style_prompt_row(raw_row, use_color=use_color)
        # The ghost text follows the cursor, which is at the end of the text,
        # only while the prompt is a single row.
        if ghost_text and len(all_rows) == 1:
            avail = max(0, inner_w - c_col)
            g_vis = truncate_display(ghost_text, avail, suffix="")
            if g_vis:
                row_display = f"{row_display}{dim_c}{g_vis}{rst}"
        padded = pad_display(row_display, inner_w)
        lines.append(f"{border_c}│{rst} {padded} {border_c}│{rst}")
    lines.append(bottom)
    return lines, 1 + vis_c_row, min(box_w - 2, 3 + c_col)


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
    git: GitInfo,
    *,
    max_width: int = 60,
    use_color: bool = True,
) -> str:
    """Format working directory and optional git branch badge within max_width."""
    if max_width <= 0:
        return ""

    git_branch = git.branch
    git_detached = git.detached
    if not git.is_repo:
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


def render_status_bar(
    status: StatusBar,
    *,
    width: int,
    use_color: bool = True,
) -> list[str]:
    """The two rows at the bottom of the footer, split by a divider.

    Left: the workspace and git branch, then the model and its settings.
    Right: the context meter, then the generation speed when known.
    """
    box_w = max(20, width)
    if box_w >= 88:
        bar_w, compact_ctx = 10, False
    elif box_w >= 64:
        bar_w, compact_ctx = 8, True
    else:
        bar_w, compact_ctx = 6, True

    ctx_str = render_context_bar(
        status.used_tokens,
        status.n_ctx,
        bar_width=bar_w,
        compact=compact_ctx,
        threshold=status.compact_threshold,
        use_color=use_color,
    )
    perf_str = status.perf_section
    usable = max(16, box_w - 2)
    sep_w = 3
    max_right = max(12, min(usable - 10, (usable - sep_w) * 48 // 100))
    r1 = truncate_display(ctx_str, max_right)
    r2 = truncate_display(perf_str, max_right) if perf_str else ""
    right_w = max(display_width(r1), display_width(r2))
    left_w = max(4, usable - sep_w - right_w)
    sep_s = f"{GRAY}│{RESET}" if use_color else "│"

    l1 = format_workspace_status(
        status.workspace, status.git, max_width=left_w, use_color=use_color
    )
    lines = [f" {pad_display(l1, left_w)} {sep_s} {r1}"]
    if r2:
        l2 = truncate_display(status.model_section, left_w)
        lines.append(f" {pad_display(l2, left_w)} {sep_s} {r2}")
    else:
        lines.append(f" {truncate_display(status.model_section, usable)}")
    return lines
