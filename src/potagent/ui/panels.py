"""Scrollable boxed UI panels for code, tools, context, and task checklists."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

from potagent.tools.formatting import (
    format_tool_args_lines,
    format_tool_args_preview,
)
from potagent.tools.spec import TodoItem
from potagent.ui.ansi import (
    BOLD,
    CHAT_LEFT_PAD,
    CYAN,
    DIM,
    GRAY,
    GREEN,
    RED,
    RESET,
    YELLOW,
    display_width,
    format_elapsed,
    pad_display,
    truncate_display,
    wrap_ansi_lines,
)
from potagent.ui.selection import RowMeta

CODE_BLOCK_MAX_HEIGHT = 14
TOOL_BLOCK_MAX_HEIGHT = 18
CONTEXT_PANEL_MAX_HEIGHT = 18

# How many boxes keep their wrapped rows. A frame shows a few rows of each
# box, and without this it would wrap the whole body again to find them.
_WRAPPED_BODIES = 16


def _render_copy_bottom(
    box_w: int,
    *,
    copied: bool,
    use_color: bool,
    block_id: str,
) -> tuple[str, RowMeta]:
    pad_left = " " * CHAT_LEFT_PAD
    border_c = GRAY if use_color else ""
    rst = RESET if use_color else ""
    btn_plain = "[ Copied! ]" if copied else "[ Copy ]"
    if use_color:
        btn_style = f"{GREEN}{BOLD}" if copied else f"{CYAN}{BOLD}"
        btn_styled = f"{btn_style}{btn_plain}{rst}"
    else:
        btn_styled = btn_plain

    fill_bot = max(0, box_w - 5 - len(btn_plain))
    bottom = (
        f"{pad_left}{border_c}╰{'─' * fill_bot} {rst}{btn_styled}{border_c} ─╯{rst}"
    )
    btn_start = CHAT_LEFT_PAD + 1 + fill_bot + 1
    btn_end = btn_start + len(btn_plain) - 1
    meta = RowMeta(
        min_col=CHAT_LEFT_PAD,
        code_block_id=block_id,
        copy_span=(btn_start, btn_end),
    )
    return bottom, meta


def _render_collapsed_panel_row(
    *,
    prefix_plain: str,
    prefix_styled: str,
    detail_plain: str,
    box_w: int,
    use_color: bool,
    block_id: str,
) -> tuple[list[str], list[RowMeta], int, int]:
    pad_left = " " * CHAT_LEFT_PAD
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""
    avail_rest = box_w - display_width(prefix_plain) - 1
    if avail_rest >= 4:
        vis_rest = truncate_display(detail_plain, avail_rest)
        plain_line = f"{prefix_plain} {vis_rest}"
    else:
        vis_rest = ""
        plain_line = truncate_display(prefix_plain, box_w)
    rest_c = f"{dim_c}{vis_rest}{rst}" if (use_color and vis_rest) else vis_rest
    rendered = f"{pad_left}{prefix_styled}" + (f" {rest_c}" if rest_c else "")
    t_end = CHAT_LEFT_PAD + display_width(plain_line) - 1
    meta0 = RowMeta(
        min_col=CHAT_LEFT_PAD,
        code_block_id=block_id,
        tool_toggle_span=(CHAT_LEFT_PAD, max(CHAT_LEFT_PAD, t_end)),
    )
    return [rendered], [meta0], 0, 0


def _box_top(
    title_styled: str,
    title_w: int,
    range_lbl: str,
    box_w: int,
    *,
    use_color: bool,
) -> str:
    """The top border of a box: its title, then the scroll range if any."""
    pad_left = " " * CHAT_LEFT_PAD
    border_c = GRAY if use_color else ""
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""
    head = f"{pad_left}{border_c}╭─{rst}{title_styled}{border_c}"
    if range_lbl:
        fill = max(0, box_w - 4 - title_w - len(range_lbl))
        return f"{head}{'─' * fill}{rst}{dim_c}{range_lbl}{rst}{border_c}─╮{rst}"
    fill = max(0, box_w - 3 - title_w)
    return f"{head}{'─' * fill}╮{rst}"


def _render_scroll_box(
    *,
    rows: Sequence[str],
    box_w: int,
    scroll_offset: int,
    max_height: int,
    copied: bool,
    use_color: bool,
    block_id: str,
    follow_tail: bool,
    build_header: Callable[[int, str], tuple[str, tuple[int, int] | None]],
) -> tuple[list[str], list[RowMeta], int, int]:
    """Box the rows that fit, rows being already wrapped to the box."""
    pad_left = " " * CHAT_LEFT_PAD
    inner_w = box_w - 4
    border_c = GRAY if use_color else ""
    rst = RESET if use_color else ""

    all_rows = rows or [""]
    total = len(all_rows)
    visible_h = min(total, max(1, max_height))
    max_scroll = max(0, total - visible_h)
    offset = max_scroll if follow_tail else max(0, min(scroll_offset, max_scroll))
    visible = all_rows[offset : offset + visible_h]

    range_lbl = f" {offset + 1}-{offset + visible_h}/{total} " if max_scroll > 0 else ""
    top, toggle_span = build_header(box_w, range_lbl)
    lines: list[str] = [top]
    metas: list[RowMeta] = [
        RowMeta(
            min_col=CHAT_LEFT_PAD,
            code_block_id=block_id,
            tool_toggle_span=toggle_span,
        )
    ]

    body_min = CHAT_LEFT_PAD + 2
    body_max = CHAT_LEFT_PAD + box_w - 3
    body_meta = RowMeta(min_col=body_min, max_col=body_max, code_block_id=block_id)
    for row in visible:
        padded = pad_display(row, inner_w)
        lines.append(f"{pad_left}{border_c}│{rst} {padded} {border_c}│{rst}")
        metas.append(body_meta)

    bottom, bottom_meta = _render_copy_bottom(
        box_w, copied=copied, use_color=use_color, block_id=block_id
    )
    lines.append(bottom)
    metas.append(bottom_meta)
    return lines, metas, offset, max_scroll


@functools.lru_cache(maxsize=_WRAPPED_BODIES)
def _wrap_code(code: str, inner_w: int) -> tuple[str, ...]:
    # A carriage return inside a row would send the cursor back to column 0.
    norm_code = code.replace("\r\n", "\n").replace("\r", "\n")
    return tuple(wrap_ansi_lines(norm_code.split("\n"), inner_w))


def render_code_block(
    code: str,
    *,
    lang: str,
    width: int,
    scroll_offset: int = 0,
    max_height: int = CODE_BLOCK_MAX_HEIGHT,
    copied: bool = False,
    use_color: bool = True,
    block_id: str = "",
    follow_tail: bool = False,
) -> tuple[list[str], list[RowMeta], int, int]:
    """Render a scrollable boxed code block with a bottom-right [ Copy ] button."""
    box_w = max(20, width - CHAT_LEFT_PAD)
    title_c = f"{CYAN}{BOLD}" if use_color else ""
    rst = RESET if use_color else ""

    def _build_header(bw: int, range_lbl: str) -> tuple[str, None]:
        # Leave room for the borders and the scroll range label.
        overhead = (4 + len(range_lbl)) if range_lbl else 3
        lang_budget = max(1, min(max(4, bw // 2), bw - overhead - 2))
        lang_lbl = f" {truncate_display(lang or 'code', lang_budget)} "
        top = _box_top(
            f"{title_c}{lang_lbl}{rst}",
            display_width(lang_lbl),
            range_lbl,
            bw,
            use_color=use_color,
        )
        return top, None

    return _render_scroll_box(
        rows=_wrap_code(code, box_w - 4),
        box_w=box_w,
        scroll_offset=scroll_offset,
        max_height=max_height,
        copied=copied,
        use_color=use_color,
        block_id=block_id,
        follow_tail=follow_tail,
        build_header=_build_header,
    )


def _build_tool_body(
    name: str,
    arguments_raw: str,
    output: str,
    status: str,
    inner_w: int,
    *,
    use_color: bool,
) -> tuple[list[str], str]:
    border_c = GRAY if use_color else ""
    arg_lines = format_tool_args_lines(arguments_raw)
    copy_parts = [name or "tool", *arg_lines]
    raw_body: list[str] = []
    for ln in arg_lines:
        if (
            use_color
            and not ln.startswith("  ")
            and not ln.startswith("(")
            and ":" in ln
        ):
            k_part, rest = ln.split(":", 1)
            raw_body.append(f"{CYAN}{k_part}:{RESET}{rest}")
        else:
            raw_body.append(ln)

    if status in ("ok", "error") or output:
        sec_lbl = " error " if status == "error" else " output "
        rule_fill = max(1, inner_w - 2 - len(sec_lbl))
        rule = truncate_display(f"──{sec_lbl}{'─' * rule_fill}", inner_w, suffix="")
        if use_color:
            sec_c = RED if status == "error" else border_c
            raw_body.append(f"{sec_c}{rule}{RESET}")
        else:
            raw_body.append(rule)
        out_lines = output.splitlines() if output else ["(no output)"]
        copy_parts.append(f"--- {sec_lbl.strip()} ---")
        copy_parts.extend(out_lines)
        for ol in out_lines:
            if status == "error" and use_color and ol:
                raw_body.append(f"{RED}{ol}{RESET}")
            else:
                raw_body.append(ol)

    return raw_body, "\n".join(copy_parts)


@functools.lru_cache(maxsize=_WRAPPED_BODIES)
def _wrap_tool_body(
    name: str,
    arguments_raw: str,
    output: str,
    status: str,
    inner_w: int,
    use_color: bool,
) -> tuple[tuple[str, ...], str]:
    """The wrapped rows of a tool box and the text its copy button gives."""
    raw_body, copy_text = _build_tool_body(
        name, arguments_raw, output, status, inner_w, use_color=use_color
    )
    return tuple(wrap_ansi_lines(raw_body, inner_w)), copy_text


def _tool_status_meta(
    status: str,
    elapsed: float | None,
    spinner_char: str,
    *,
    use_color: bool,
) -> tuple[str, str, str]:
    rst = RESET if use_color else ""
    if status in ("streaming", "running"):
        icon_plain = spinner_char
        icon_styled = f"{CYAN}{spinner_char}{rst}" if use_color else icon_plain
        if status == "running" and elapsed is not None and elapsed >= 0.1:
            state_txt = f"running · {format_elapsed(elapsed)}"
        else:
            state_txt = status
        return icon_plain, icon_styled, state_txt
    if status == "error":
        icon_plain = "✗"
        icon_styled = f"{RED}✗{rst}" if use_color else icon_plain
        el_s = f" · {format_elapsed(elapsed)}" if elapsed is not None else ""
        return icon_plain, icon_styled, f"error{el_s}"
    icon_plain = "✓"
    icon_styled = f"{GREEN}✓{rst}" if use_color else icon_plain
    state_txt = format_elapsed(elapsed) if elapsed is not None else "done"
    return icon_plain, icon_styled, state_txt


def _render_collapsed_tool_row(
    *,
    tool_label: str,
    arguments_raw: str,
    output: str,
    state_txt: str,
    icon_plain: str,
    icon_styled: str,
    box_w: int,
    use_color: bool,
    block_id: str,
) -> tuple[list[str], list[RowMeta], int, int]:
    rst = RESET if use_color else ""
    detail_parts = [state_txt]
    if output:
        n_out = len(output.splitlines())
        detail_parts.append("1 line" if n_out == 1 else f"{n_out} lines")
    detail_str = f"[{' · '.join(detail_parts)}]"

    name_fit = truncate_display(tool_label, max(1, box_w - 4))
    prefix_plain = f"▸ {icon_plain} {name_fit}"
    args_budget = (
        box_w - display_width(prefix_plain) - 1 - display_width(detail_str) - 3
    )
    args_prev = (
        format_tool_args_preview(arguments_raw, max_len=args_budget)
        if args_budget >= 6
        else ""
    )
    args_part = f"({args_prev}) " if args_prev else ""
    chev_c = f"{GRAY}▸{rst}" if use_color else "▸"
    name_c = f"{CYAN}{BOLD}{name_fit}{rst}" if use_color else name_fit
    return _render_collapsed_panel_row(
        prefix_plain=prefix_plain,
        prefix_styled=f"{chev_c} {icon_styled} {name_c}",
        detail_plain=f"{args_part}{detail_str}",
        box_w=box_w,
        use_color=use_color,
        block_id=block_id,
    )


def render_tool_block(
    *,
    name: str,
    arguments_raw: str,
    output: str = "",
    status: str = "ok",
    elapsed: float | None = None,
    spinner_char: str = "⠋",
    width: int,
    scroll_offset: int = 0,
    max_height: int = TOOL_BLOCK_MAX_HEIGHT,
    copied: bool = False,
    use_color: bool = True,
    block_id: str = "",
    follow_tail: bool = False,
    collapsed: bool = False,
) -> tuple[list[str], list[RowMeta], int, int, str]:
    """Render a scrollable boxed tool call panel (or compacted single line)."""
    box_w = max(24, width - CHAT_LEFT_PAD)
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""

    icon_plain, icon_styled, state_txt = _tool_status_meta(
        status, elapsed, spinner_char, use_color=use_color
    )

    tool_label = name or "tool"
    if collapsed:
        lines, metas, offset, max_scroll = _render_collapsed_tool_row(
            tool_label=tool_label,
            arguments_raw=arguments_raw,
            output=output,
            state_txt=state_txt,
            icon_plain=icon_plain,
            icon_styled=icon_styled,
            box_w=box_w,
            use_color=use_color,
            block_id=block_id,
        )
        return lines, metas, offset, max_scroll, ""

    rows, copy_text = _wrap_tool_body(
        name, arguments_raw, output, status, box_w - 4, use_color
    )

    def _build_header(bw: int, range_lbl: str) -> tuple[str, tuple[int, int]]:
        overhead = (len(range_lbl) + 5) if range_lbl else 4
        max_title_w = max(8, bw - overhead)
        raw_title = truncate_display(
            f"{tool_label} ({state_txt})", max(4, max_title_w - 6)
        )
        if use_color and " (" in raw_title:
            t_name, t_state = raw_title.split(" (", 1)
            title_body = f"{CYAN}{BOLD}{t_name}{rst} {dim_c}({t_state}{rst}"
        elif use_color:
            title_body = f"{CYAN}{BOLD}{raw_title}{rst}"
        else:
            title_body = raw_title
        chev_styled = f"{GRAY}▾{rst}" if use_color else "▾"
        top = _box_top(
            f" {chev_styled} {icon_styled} {title_body} ",
            display_width(f" ▾ {icon_plain} {raw_title} "),
            range_lbl,
            bw,
            use_color=use_color,
        )
        toggle_start = CHAT_LEFT_PAD + 3
        toggle_end = toggle_start + display_width(f"▾ {icon_plain} {raw_title}") - 1
        return top, (toggle_start, max(toggle_start, toggle_end))

    lines, metas, offset, max_scroll = _render_scroll_box(
        rows=rows,
        box_w=box_w,
        scroll_offset=scroll_offset,
        max_height=max_height,
        copied=copied,
        use_color=use_color,
        block_id=block_id,
        follow_tail=follow_tail,
        build_header=_build_header,
    )
    return lines, metas, offset, max_scroll, copy_text


@functools.lru_cache(maxsize=_WRAPPED_BODIES)
def _wrap_context_body(body: str, inner_w: int, use_color: bool) -> tuple[str, ...]:
    styled_body: list[str] = []
    for ln in body.splitlines() if body else ["(empty)"]:
        if not use_color or not ln:
            styled_body.append(ln)
        elif ln.startswith("── "):
            styled_body.append(f"{YELLOW}{ln}{RESET}")
        elif ln.startswith("## "):
            styled_body.append(f"{CYAN}{BOLD}{ln}{RESET}")
        elif ln.startswith("Tip: "):
            styled_body.append(f"{DIM}{ln}{RESET}")
        else:
            styled_body.append(ln)
    return tuple(wrap_ansi_lines(styled_body, inner_w))


def render_context_panel(
    *,
    title: str,
    body: str,
    width: int,
    scroll_offset: int = 0,
    max_height: int = CONTEXT_PANEL_MAX_HEIGHT,
    copied: bool = False,
    use_color: bool = True,
    block_id: str = "",
    collapsed: bool = False,
) -> tuple[list[str], list[RowMeta], int, int, str]:
    """Render a scrollable, collapsible boxed context inspection panel."""
    box_w = max(24, width - CHAT_LEFT_PAD)
    rst = RESET if use_color else ""

    copy_text = body or ""
    panel_title = title or "Context"

    if collapsed:
        n_lines = len(body.splitlines()) if body else 1
        cnt_lbl = "1 line" if n_lines == 1 else f"{n_lines} lines"
        title_fit = truncate_display(panel_title, max(4, box_w - 4))
        chev_c = f"{GRAY}▸{rst}" if use_color else "▸"
        icon_c = f"{YELLOW}◇{rst}" if use_color else "◇"
        title_c = f"{YELLOW}{BOLD}{title_fit}{rst}" if use_color else title_fit
        lines, metas, offset, max_scroll = _render_collapsed_panel_row(
            prefix_plain=f"▸ ◇ {title_fit}",
            prefix_styled=f"{chev_c} {icon_c} {title_c}",
            detail_plain=f"[{cnt_lbl} · click to expand]",
            box_w=box_w,
            use_color=use_color,
            block_id=block_id,
        )
        return lines, metas, offset, max_scroll, copy_text

    def _build_header(bw: int, range_lbl: str) -> tuple[str, tuple[int, int]]:
        avail_title = max(
            1,
            # title_plain adds six cells (" ▾ ◇ " and a trailing space).
            (bw - 4 - len(range_lbl) - 6) if range_lbl else (bw - 3 - 6),
        )
        title_vis = truncate_display(panel_title, avail_title)
        chev_s = f"{GRAY}▾{rst}" if use_color else "▾"
        icon_s = f"{YELLOW}◇{rst}" if use_color else "◇"
        title_s = f"{YELLOW}{BOLD}{title_vis}{rst}" if use_color else title_vis
        top = _box_top(
            f" {chev_s} {icon_s} {title_s} ",
            display_width(f" ▾ ◇ {title_vis} "),
            range_lbl,
            bw,
            use_color=use_color,
        )
        toggle_start = CHAT_LEFT_PAD + 3
        toggle_end = toggle_start + display_width(f"▾ ◇ {title_vis}") - 1
        return top, (toggle_start, max(toggle_start, toggle_end))

    lines, metas, offset, max_scroll = _render_scroll_box(
        rows=_wrap_context_body(body, box_w - 4, use_color),
        box_w=box_w,
        scroll_offset=scroll_offset,
        max_height=max_height,
        copied=copied,
        use_color=use_color,
        block_id=block_id,
        follow_tail=False,
        build_header=_build_header,
    )
    return lines, metas, offset, max_scroll, copy_text


def render_todo_block(
    todos: Sequence[TodoItem],
    *,
    width: int,
    max_visible: int = 8,
    spinner_char: str = "⠋",
    active: bool = False,
    use_color: bool = True,
) -> list[str]:
    """Render a compact boxed task checklist pinned above the prompt box."""
    if not todos:
        return []

    box_w = max(20, width)
    inner_w = box_w - 4
    total = len(todos)
    done_n = sum(1 for t in todos if t.status == "done")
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
        title = f" Tasks ({done_n}/{total} done · {cap}/{total} shown) "
    else:
        start, end = 0, total
        title = f" Tasks ({done_n}/{total} done) "

    border_c = GRAY if use_color else ""
    title_c = f"{CYAN}{BOLD}" if use_color else ""
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""

    title_vis = truncate_display(title, max(6, box_w - 4), suffix=" ")
    fill = max(0, box_w - 3 - display_width(title_vis))
    top = f"{border_c}╭─{rst}{title_c}{title_vis}{rst}{border_c}{'─' * fill}╮{rst}"
    bottom = f"{border_c}╰{'─' * (box_w - 2)}╯{rst}"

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
    return lines
