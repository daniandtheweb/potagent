"""Zero-dependency ANSI Markdown parser and renderer for terminal chat output."""

from __future__ import annotations

import re
from dataclasses import dataclass

from potagent.ui.ansi import (
    BOLD,
    BOLD_ITALIC,
    CYAN,
    DIM,
    GRAY,
    GREEN,
    ITALIC,
    RESET,
    STRIKE,
    UNDERLINE,
    YELLOW,
    display_width,
    wrap_ansi_lines,
)

_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_QUOTE_RE = re.compile(r"^>\s?(.*)$")
_TASK_RE = re.compile(r"^(\s*)[*+-]\s+\[([ xX])\]\s+(.*)$")
_BULLET_RE = re.compile(r"^(\s*)[*+-]\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d+\.)\s+(.*)$")

_CODE_OR_ESCAPE_RE = re.compile(
    r"(?<!`)(`+)(?!`)([^\n]+?)(?<!`)\1(?!`)|\\([\\`*_{}\[\]()#+\-.!~|])"
)
_LINK_PLACEHOLDER_RE = re.compile(r"\x00L(\d+)\x00")
_CODE_PLACEHOLDER_RE = re.compile(r"\x00C(\d+)\x00")
_ESCAPE_PLACEHOLDER_RE = re.compile(r"\x00E(\d+)\x00")
_SGR_OR_LINK_RE = re.compile(r"(\x1b\[[0-9;]*m|\x00L\d+\x00)")
_SGR_OR_PLACEHOLDER_RE = re.compile(r"(\x1b\[[0-9;]*m|\x00C\d+\x00)")
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\n]+)\)")
_BOLD_ITALIC_RE = re.compile(r"(?<!\*)\*\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*\*(?!\*)")
_BOLD_ITALIC_UNDER_RE = re.compile(r"(?<![\w\\])___(?!\s)([^_\n]+?)(?<!\s)___(?!\w)")
_BOLD_RE = re.compile(r"\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*")
_BOLD_UNDER_RE = re.compile(r"(?<![\w\\])__(?!\s)([^_\n]+?)(?<!\s)__(?!\w)")
_STRIKE_RE = re.compile(r"~~(?!\s)([^~\n]+?)(?<!\s)~~")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<![\w\\])_(?!\s)([^_\n]+?)(?<!\s)_(?!\w)")

_TABLE_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")
_TABLE_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_MAX_QUOTE_DEPTH = 6


@dataclass(frozen=True, slots=True)
class ProseBlock:
    """Markdown prose section between fenced code blocks."""

    text: str


@dataclass(frozen=True, slots=True)
class CodeBlock:
    """Fenced code block extracted from Markdown."""

    lang: str
    code: str


@dataclass(frozen=True, slots=True)
class TableBlock:
    """GFM Markdown pipe table extracted from prose."""

    headers: tuple[str, ...]
    alignments: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


MarkdownBlock = ProseBlock | CodeBlock | TableBlock


def _dedent_fence(lines: list[str], indent: str) -> str:
    if not indent or not lines:
        return "\n".join(lines)
    n = len(indent)
    if all((not ln or ln.startswith(indent)) for ln in lines):
        return "\n".join(ln[n:] if ln else "" for ln in lines)
    return "\n".join(lines)


def _count_backticks(text: str, start: int) -> int:
    end = start
    length = len(text)
    while end < length and text[end] == "`":
        end += 1
    return end - start


def _has_closing_ticks(text: str, start: int, run: int) -> bool:
    idx = start
    length = len(text)
    while idx < length:
        if text[idx] == "`":
            found = _count_backticks(text, idx)
            if found == run:
                return True
            idx += found
            continue
        idx += 1
    return False


def _trim_outer_pipes(stripped: str, cells: list[str]) -> list[str]:
    if stripped.startswith("|") and cells and cells[0] == "":
        cells = cells[1:]
    if (
        stripped.endswith("|")
        and not stripped.endswith("\\|")
        and cells
        and cells[-1] == ""
    ):
        cells = cells[:-1]
    return cells


def _split_table_row(line: str) -> list[str] | None:
    """Split a GFM pipe-table row into stripped cell strings, or None if invalid."""
    stripped = line.strip()
    if not stripped or stripped.startswith(">") or "|" not in stripped:
        return None

    cells: list[str] = []
    cur: list[str] = []
    idx = 0
    length = len(stripped)
    tick_len = 0
    while idx < length:
        ch = stripped[idx]
        if ch == "\\" and idx + 1 < length and stripped[idx + 1] == "|":
            cur.append("|")
            idx += 2
            continue
        if ch == "`":
            run = _count_backticks(stripped, idx)
            cur.append("`" * run)
            if tick_len == 0 and _has_closing_ticks(stripped, idx + run, run):
                tick_len = run
            elif tick_len == run:
                tick_len = 0
            idx += run
            continue
        if ch == "|" and tick_len == 0:
            cells.append("".join(cur).strip())
            cur = []
            idx += 1
            continue
        cur.append(ch)
        idx += 1
    cells.append("".join(cur).strip())

    trimmed = _trim_outer_pipes(stripped, cells)
    return trimmed if trimmed else None


def _parse_table_separator(line: str, expected_cols: int) -> tuple[str, ...] | None:
    """Validate a GFM table delimiter row and return column alignments."""
    if expected_cols <= 0:
        return None
    cells = _split_table_row(line)
    if not cells or len(cells) != expected_cols:
        return None

    alignments: list[str] = []
    for cell in cells:
        if not _TABLE_SEP_CELL_RE.match(cell):
            return None
        left = cell.startswith(":")
        right = cell.endswith(":")
        if left and right:
            alignments.append("center")
        elif right:
            alignments.append("right")
        else:
            alignments.append("left")
    return tuple(alignments)


def _try_parse_table(lines: list[str], idx: int) -> tuple[TableBlock, int] | None:
    if idx + 1 >= len(lines):
        return None
    headers = _split_table_row(lines[idx])
    aligns = _parse_table_separator(lines[idx + 1], len(headers)) if headers else None
    if not headers or aligns is None:
        return None

    ncols = len(headers)
    cur = idx + 2
    rows: list[tuple[str, ...]] = []
    while cur < len(lines):
        row_line = lines[cur]
        if not row_line.strip() or _FENCE_RE.match(row_line):
            break
        row_cells = _split_table_row(row_line)
        if row_cells is None:
            break
        rows.append(tuple((row_cells + [""] * ncols)[:ncols]))
        cur += 1
    return (
        TableBlock(
            headers=tuple(headers),
            alignments=aligns,
            rows=tuple(rows),
        ),
        cur,
    )


def _is_closing_fence(
    fence_m: re.Match[str] | None, fence_char: str, fence_len: int
) -> bool:
    return bool(
        fence_m
        and fence_m.group(2)[0] == fence_char
        and len(fence_m.group(2)) >= fence_len
        and not fence_m.group(3).strip()
    )


def parse_markdown_blocks(text: str) -> list[MarkdownBlock]:
    """Split Markdown into ProseBlock, CodeBlock, and TableBlock segments."""
    if not text:
        return []

    blocks: list[MarkdownBlock] = []
    prose_lines: list[str] = []
    code_lines: list[str] = []
    in_code = False
    fence_char = ""
    fence_len = 0
    fence_indent = ""
    code_lang = "code"

    lines = text.split("\n")
    idx = 0
    total = len(lines)
    while idx < total:
        line = lines[idx]
        fence_m = _FENCE_RE.match(line)
        if in_code:
            if _is_closing_fence(fence_m, fence_char, fence_len):
                blocks.append(
                    CodeBlock(
                        lang=code_lang,
                        code=_dedent_fence(code_lines, fence_indent),
                    )
                )
                in_code = False
                fence_char = ""
                fence_len = 0
                fence_indent = ""
                code_lines = []
            else:
                code_lines.append(line)
            idx += 1
            continue

        if fence_m:
            indent, marker, raw_info = (
                fence_m.group(1),
                fence_m.group(2),
                fence_m.group(3),
            )
            # Single-line ```inline``` is prose, not an opening fence.
            if not (marker[0] == "`" and "`" in raw_info):
                if prose_lines:
                    blocks.append(ProseBlock("\n".join(prose_lines)))
                    prose_lines = []
                in_code = True
                fence_char = marker[0]
                fence_len = len(marker)
                fence_indent = indent
                code_lang = raw_info.strip() or "code"
                code_lines = []
                idx += 1
                continue

        if (parsed_table := _try_parse_table(lines, idx)) is not None:
            if prose_lines:
                blocks.append(ProseBlock("\n".join(prose_lines)))
                prose_lines = []
            table_block, idx = parsed_table
            blocks.append(table_block)
            continue

        prose_lines.append(line)
        idx += 1

    if in_code:
        blocks.append(
            CodeBlock(lang=code_lang, code=_dedent_fence(code_lines, fence_indent))
        )
    elif prose_lines:
        blocks.append(ProseBlock("\n".join(prose_lines)))

    return blocks


def _wrap_sgr(style: str, inner: str) -> str:
    """Wrap text in an SGR sequence and preserve it past any inner resets."""
    body = inner.replace(RESET, f"{RESET}{style}")
    if body.endswith(f"{RESET}{style}"):
        return f"{style}{body[: -len(style)]}"
    return f"{style}{body}{RESET}"


def _style_emphasis(seg: str, *, use_color: bool) -> str:
    if use_color:
        out = _BOLD_ITALIC_RE.sub(lambda m: _wrap_sgr(BOLD_ITALIC, m.group(1)), seg)
        out = _BOLD_ITALIC_UNDER_RE.sub(
            lambda m: _wrap_sgr(BOLD_ITALIC, m.group(1)), out
        )
        out = _ITALIC_STAR_RE.sub(lambda m: _wrap_sgr(ITALIC, m.group(1)), out)
        out = _ITALIC_UNDER_RE.sub(lambda m: _wrap_sgr(ITALIC, m.group(1)), out)
        out = _BOLD_RE.sub(lambda m: _wrap_sgr(BOLD, m.group(1)), out)
        out = _BOLD_UNDER_RE.sub(lambda m: _wrap_sgr(BOLD, m.group(1)), out)
        out = _STRIKE_RE.sub(lambda m: _wrap_sgr(STRIKE, m.group(1)), out)
        out = _ITALIC_STAR_RE.sub(lambda m: _wrap_sgr(ITALIC, m.group(1)), out)
        out = _ITALIC_UNDER_RE.sub(lambda m: _wrap_sgr(ITALIC, m.group(1)), out)
        return out

    out = _BOLD_ITALIC_RE.sub(r"\1", seg)
    out = _BOLD_ITALIC_UNDER_RE.sub(r"\1", out)
    out = _ITALIC_STAR_RE.sub(r"\1", out)
    out = _ITALIC_UNDER_RE.sub(r"\1", out)
    out = _BOLD_RE.sub(r"\1", out)
    out = _BOLD_UNDER_RE.sub(r"\1", out)
    out = _STRIKE_RE.sub(r"\1", out)
    out = _ITALIC_STAR_RE.sub(r"\1", out)
    out = _ITALIC_UNDER_RE.sub(r"\1", out)
    return out


def _extract_code_and_escapes(text: str) -> tuple[str, list[str], list[str]]:
    code_spans: list[str] = []
    escapes: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        ticks = match.group(1)
        if ticks is not None:
            code = match.group(2)
            if (
                len(ticks) > 1
                and len(code) >= 2
                and code.startswith(" ")
                and code.endswith(" ")
                and code.strip()
            ):
                code = code[1:-1]
            placeholder = f"\x00C{len(code_spans)}\x00"
            code_spans.append(code)
            return placeholder
        placeholder = f"\x00E{len(escapes)}\x00"
        escapes.append(match.group(3))
        return placeholder

    return _CODE_OR_ESCAPE_RE.sub(_replace, text), code_spans, escapes


def _extract_links(text: str, *, use_color: bool) -> tuple[str, list[str]]:
    links: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2)
        styled_label = _style_emphasis(label, use_color=use_color)
        if use_color:
            rendered = (
                f"{_wrap_sgr(f'{CYAN}{UNDERLINE}', styled_label)} {DIM}({url}){RESET}"
            )
        else:
            rendered = f"{styled_label} ({url})"
        placeholder = f"\x00L{len(links)}\x00"
        links.append(rendered)
        return placeholder

    return _LINK_RE.sub(_replace, text), links


def _next_nonempty_token(tokens: list[str], start: int) -> str:
    for pos in range(start, len(tokens)):
        if tokens[pos]:
            return tokens[pos]
    return ""


def _restore_links(
    text: str,
    links: list[str],
    *,
    use_color: bool,
) -> str:
    if not links:
        return text

    if not use_color:
        return _LINK_PLACEHOLDER_RE.sub(
            lambda m: (
                links[idx] if 0 <= (idx := int(m.group(1))) < len(links) else m.group(0)
            ),
            text,
        )

    tokens = _SGR_OR_LINK_RE.split(text)
    active_sgr = ""
    parts: list[str] = []
    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        if tok.startswith("\x1b["):
            active_sgr = "" if tok in (RESET, "\033[m") else f"{active_sgr}{tok}"
            parts.append(tok)
            continue
        if placeholder_m := _LINK_PLACEHOLDER_RE.fullmatch(tok):
            link_idx = int(placeholder_m.group(1))
            if 0 <= link_idx < len(links):
                rendered = links[link_idx]
                if active_sgr:
                    rendered = rendered.replace(RESET, f"{RESET}{active_sgr}")
                    nxt = _next_nonempty_token(tokens, idx + 1)
                    if nxt in (RESET, "\033[m") and rendered.endswith(
                        f"{RESET}{active_sgr}"
                    ):
                        rendered = rendered[: -len(active_sgr)]
                parts.append(rendered)
                continue
        parts.append(tok)
    return "".join(parts)


def _restore_code_spans(
    text: str,
    code_spans: list[str],
    *,
    use_color: bool,
) -> str:
    if not code_spans:
        return text

    if not use_color:
        return _CODE_PLACEHOLDER_RE.sub(
            lambda m: (
                code_spans[idx]
                if 0 <= (idx := int(m.group(1))) < len(code_spans)
                else m.group(0)
            ),
            text,
        )

    tokens = _SGR_OR_PLACEHOLDER_RE.split(text)
    active_sgr = ""
    parts: list[str] = []
    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        if tok.startswith("\x1b["):
            active_sgr = "" if tok in (RESET, "\033[m") else f"{active_sgr}{tok}"
            parts.append(tok)
            continue
        if placeholder_m := _CODE_PLACEHOLDER_RE.fullmatch(tok):
            span_idx = int(placeholder_m.group(1))
            if 0 <= span_idx < len(code_spans):
                code = code_spans[span_idx]
                nxt = _next_nonempty_token(tokens, idx + 1)
                if active_sgr and nxt in (RESET, "\033[m"):
                    parts.append(f"{YELLOW}{code}")
                else:
                    parts.append(f"{YELLOW}{code}{RESET}{active_sgr}")
                continue
        parts.append(tok)
    return "".join(parts)


def _restore_escapes(text: str, escapes: list[str]) -> str:
    if not escapes:
        return text
    return _ESCAPE_PLACEHOLDER_RE.sub(
        lambda m: (
            escapes[idx] if 0 <= (idx := int(m.group(1))) < len(escapes) else m.group(0)
        ),
        text,
    )


def _render_masked_segment(
    masked: str,
    code_spans: list[str],
    escapes: list[str],
    *,
    use_color: bool,
) -> str:
    no_links, links = _extract_links(masked, use_color=use_color)
    styled = _style_emphasis(no_links, use_color=use_color)
    with_links = _restore_links(styled, links, use_color=use_color)
    with_code = _restore_code_spans(with_links, code_spans, use_color=use_color)
    return _restore_escapes(with_code, escapes)


def render_inline_markdown(text: str, *, use_color: bool = True) -> str:
    """Render inline Markdown (code, links, bold, italic, strike) into ANSI text."""
    masked, code_spans, escapes = _extract_code_and_escapes(text)
    return _render_masked_segment(masked, code_spans, escapes, use_color=use_color)


def _wrap_with_prefix(
    first_prefix: str,
    cont_prefix: str,
    body: str,
    max_width: int | None,
) -> list[str]:
    if max_width is None:
        return [f"{first_prefix}{body}"]
    prefix_w = display_width(first_prefix)
    if prefix_w >= max_width - 1:
        return wrap_ansi_lines([f"{first_prefix}{body}"], max_width)
    wrapped = wrap_ansi_lines([body], max_width - prefix_w) or [""]
    return [
        f"{first_prefix}{line}" if idx == 0 else f"{cont_prefix}{line}"
        for idx, line in enumerate(wrapped)
    ]


def _render_prose_line(
    line: str,
    *,
    use_color: bool,
    max_width: int | None,
    depth: int = 0,
) -> list[str]:
    if _HR_RE.match(line):
        rule_w = min(24, max(1, max_width)) if max_width is not None else 24
        rule = "─" * rule_w
        return [f"{GRAY}{rule}{RESET}" if use_color else rule]

    if heading_m := _HEADING_RE.match(line):
        level = len(heading_m.group(1))
        body = render_inline_markdown(heading_m.group(2).strip(), use_color=use_color)
        styled = (
            _wrap_sgr(f"{CYAN}{BOLD}" if level <= 2 else BOLD, body)
            if use_color
            else body
        )
        return (
            wrap_ansi_lines([styled], max_width) if max_width is not None else [styled]
        )

    if quote_m := _QUOTE_RE.match(line):
        q_prefix = f"{GRAY}│{RESET} " if use_color else "│ "
        if depth < _MAX_QUOTE_DEPTH:
            inner_w = max(1, max_width - 2) if max_width is not None else None
            inner_lines = _render_prose_line(
                quote_m.group(1),
                use_color=use_color,
                max_width=inner_w,
                depth=depth + 1,
            )
            return [f"{q_prefix}{sub}" for sub in inner_lines]
        body = render_inline_markdown(quote_m.group(1), use_color=use_color)
        return _wrap_with_prefix(q_prefix, q_prefix, body, max_width)

    if task_m := _TASK_RE.match(line):
        indent, check, item_text = task_m.group(1), task_m.group(2), task_m.group(3)
        done = check.lower() == "x"
        if done:
            marker = f"{GREEN}☑{RESET}" if use_color else "☑"
        else:
            marker = f"{GRAY}☐{RESET}" if use_color else "☐"
        cont = " " * (display_width(indent) + 2)
        body = render_inline_markdown(item_text, use_color=use_color)
        return _wrap_with_prefix(f"{indent}{marker} ", cont, body, max_width)

    if bullet_m := _BULLET_RE.match(line):
        indent, item_text = bullet_m.group(1), bullet_m.group(2)
        bullet = f"{CYAN}•{RESET}" if use_color else "•"
        cont = " " * (display_width(indent) + 2)
        body = render_inline_markdown(item_text, use_color=use_color)
        return _wrap_with_prefix(f"{indent}{bullet} ", cont, body, max_width)

    if ord_m := _ORDERED_RE.match(line):
        indent, num, item_text = ord_m.group(1), ord_m.group(2), ord_m.group(3)
        num_txt = f"{CYAN}{num}{RESET}" if use_color else num
        cont = " " * (display_width(indent) + len(num) + 1)
        body = render_inline_markdown(item_text, use_color=use_color)
        return _wrap_with_prefix(f"{indent}{num_txt} ", cont, body, max_width)

    body = render_inline_markdown(line, use_color=use_color)
    return wrap_ansi_lines([body], max_width) if max_width is not None else [body]


def render_prose_lines(
    text: str,
    *,
    use_color: bool = True,
    max_width: int | None = None,
) -> list[str]:
    """Render non-fenced Markdown prose into ANSI-styled terminal lines."""
    if not text:
        return []

    out: list[str] = []
    for line in text.split("\n"):
        out.extend(_render_prose_line(line, use_color=use_color, max_width=max_width))
    return out


def _wrap_cell_ansi(text: str, width: int) -> list[str]:
    """Wrap an ANSI-styled table cell to width columns while preserving SGR."""
    return wrap_ansi_lines([text], width)


def _align_ansi_cell(text: str, width: int, align: str) -> str:
    pad = max(0, width - display_width(text))
    if align == "right":
        return (" " * pad) + text
    if align == "center":
        left = pad // 2
        return (" " * left) + text + (" " * (pad - left))
    return text + (" " * pad)


def _compute_table_widths(
    ideal: list[int],
    max_width: int,
) -> list[int]:
    """Allocate responsive column widths via water-filling within max_width."""
    ncols = len(ideal)
    avail = max(ncols, max_width - (3 * ncols + 1))
    if sum(ideal) <= avail:
        return ideal

    widths = [0] * ncols
    rem_cols = list(range(ncols))
    rem_budget = avail
    while rem_cols:
        share = max(1, rem_budget // len(rem_cols))
        settled = [j for j in rem_cols if ideal[j] <= share]
        if not settled:
            base = max(1, rem_budget // len(rem_cols))
            extra = max(0, rem_budget - base * len(rem_cols))
            for pos, j in enumerate(rem_cols):
                widths[j] = base + (1 if pos < extra else 0)
            break
        for j in settled:
            widths[j] = ideal[j]
            rem_budget -= ideal[j]
        rem_cols = [j for j in rem_cols if j not in settled]
    return widths


def _render_table_cell(cell: str, *, use_color: bool) -> str:
    masked, code_spans, escapes = _extract_code_and_escapes(cell)
    segments = _TABLE_BR_RE.split(masked)
    if len(segments) == 1:
        return _render_masked_segment(masked, code_spans, escapes, use_color=use_color)
    rendered = [
        _render_masked_segment(seg.strip(), code_spans, escapes, use_color=use_color)
        for seg in segments
    ]
    return "\n".join(rendered)


def _cell_display_width(cell: str) -> int:
    return max((display_width(part) for part in cell.split("\n")), default=0)


def render_table_lines(
    block: TableBlock,
    *,
    max_width: int = 80,
    use_color: bool = True,
) -> list[str]:
    """Render a TableBlock into Unicode box-drawn ANSI lines within max_width."""
    ncols = len(block.headers)
    if ncols == 0:
        return []

    hdr_style = f"{BOLD}{CYAN}"
    styled_headers: list[str] = []
    for header in block.headers:
        body = _render_table_cell(header, use_color=use_color)
        if use_color:
            styled_headers.append(
                "\n".join(_wrap_sgr(hdr_style, part) for part in body.split("\n"))
            )
        else:
            styled_headers.append(body)

    styled_rows = [
        [_render_table_cell(cell, use_color=use_color) for cell in row]
        for row in block.rows
    ]

    ideal = [
        max(
            [1, _cell_display_width(styled_headers[j])]
            + [_cell_display_width(row[j]) for row in styled_rows]
        )
        for j in range(ncols)
    ]
    widths = _compute_table_widths(ideal, max_width)

    vbar = f"{GRAY}│{RESET}" if use_color else "│"

    def _border(left: str, mid: str, right: str) -> str:
        inner = mid.join("─" * (w + 2) for w in widths)
        raw = f"{left}{inner}{right}"
        return f"{GRAY}{raw}{RESET}" if use_color else raw

    def _emit_row(cells: list[str]) -> list[str]:
        wrapped = [_wrap_cell_ansi(cells[j], widths[j]) for j in range(ncols)]
        height = max(len(col_lines) for col_lines in wrapped)
        row_out: list[str] = []
        for r_idx in range(height):
            rendered_cells = [
                _align_ansi_cell(
                    wrapped[c_idx][r_idx] if r_idx < len(wrapped[c_idx]) else "",
                    widths[c_idx],
                    block.alignments[c_idx],
                )
                for c_idx in range(ncols)
            ]
            row_out.append(f"{vbar} " + f" {vbar} ".join(rendered_cells) + f" {vbar}")
        return row_out

    out: list[str] = [_border("╭", "┬", "╮")]
    out.extend(_emit_row(styled_headers))
    out.append(_border("├", "┼", "┤"))
    for row in styled_rows:
        out.extend(_emit_row(row))
    out.append(_border("╰", "┴", "╯"))
    return out
