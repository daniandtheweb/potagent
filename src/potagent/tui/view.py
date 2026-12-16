"""Chat view expansion, footer assembly, and screen frame rendering."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from potagent.agent import implicit_system_prompt as agent_implicit_system_prompt
from potagent.sessions import SessionSummary, list_sessions
from potagent.tree import ChatEntry
from potagent.tui.completions import argument_hint, awaits_argument, get_completions
from potagent.tui.overlays.base import overlay_frame
from potagent.ui.ansi import (
    ASSISTANT_MARKER,
    BOLD,
    CHAT_LEFT_PAD,
    CYAN,
    DIM,
    GRAY,
    GREEN,
    ITALIC,
    MAGENTA,
    RESET,
    SPINNER_FRAMES,
    USER_BG,
    USER_FG,
    USER_MARKER,
    YELLOW,
    display_width,
    format_elapsed,
    wrap_ansi_lines,
)
from potagent.ui.footer import (
    CompletionItem,
    StatusBar,
    render_command_menu,
    render_prompt_box,
    render_status_bar,
    render_todo_list,
)
from potagent.ui.markdown import (
    CodeBlock,
    ProseBlock,
    TableBlock,
    parse_markdown_blocks,
    render_prose_lines,
    render_table_lines,
)
from potagent.ui.panels import (
    render_code_block,
    render_context_panel,
    render_tool_block,
)
from potagent.ui.screen import Overlay, render_full_screen
from potagent.ui.selection import RowMeta, clip_selection_start

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


# The row metadata of plain chat text: selectable from the left padding on
_PAD_META = RowMeta(min_col=CHAT_LEFT_PAD)


def implicit_system_prompt(tui: InlineTUI) -> str | None:
    """Compute the implicit system prompt sent when messages lack one."""
    return agent_implicit_system_prompt(
        tui.messages,
        tui.config.workspace,
        tools_enabled=tui._tools_enabled,
        registry=tui._tools,
        agents_file=tui.config.agents_file,
        project_agents_file=tui.config.project_agents_file,
        project_claude_file=tui.config.project_claude_file,
        skills=tui._skills.skills,
    )


def active_tool_schemas(tui: InlineTUI) -> list[dict[str, Any]] | None:
    """Return active OpenAI tool schemas sent to the model, or None."""
    if not tui._tools_enabled:
        return None
    schemas = tui._tools.schemas()
    return schemas or None


def format_user_block(tui: InlineTUI, text: str, cols: int) -> list[str]:
    """Render a user prompt block with the turn marker on line 1."""
    inner_w = max(1, cols - 2)
    wrapped = wrap_ansi_lines(text.split("\n"), inner_w)
    out: list[str] = []
    for idx, raw_line in enumerate(wrapped):
        if tui._use_color:
            prefix = f"{BOLD}{CYAN}{USER_MARKER}{RESET}{USER_BG} " if idx == 0 else "  "
            content = f"{prefix}{USER_FG}{raw_line}"
            pad = " " * max(0, cols - display_width(content))
            out.append(f"{USER_BG}{content}{pad}{RESET}")
        else:
            prefix = f"{USER_MARKER} " if idx == 0 else "  "
            out.append(f"{prefix}{raw_line}")
    return out


def _stamp_assistant_marker(tui: InlineTUI, lines: list[str]) -> bool:
    pad = " " * CHAT_LEFT_PAD
    marker = f"{tui._c(f'{BOLD}{MAGENTA}', ASSISTANT_MARKER)} "
    for idx, line in enumerate(lines):
        if line.startswith(pad):
            lines[idx] = marker + line[CHAT_LEFT_PAD:]
            return True
    return False


def _pad_prewrapped_lines(lines: list[str]) -> tuple[list[str], list[RowMeta]]:
    pad = " " * CHAT_LEFT_PAD
    padded = [f"{pad}{line}" if line else "" for line in lines]
    return padded, [_PAD_META] * len(lines)


def render_pad_lines(
    lines: list[str],
    wrap_w: int,
    *,
    thinking_id: int | None = None,
) -> tuple[list[str], list[RowMeta]]:
    """Wrap ANSI lines with CHAT_LEFT_PAD and matching RowMeta entries."""
    padded, meta = _pad_prewrapped_lines(wrap_ansi_lines(lines, wrap_w))
    if thinking_id is not None:
        thinking_meta = RowMeta(min_col=CHAT_LEFT_PAD, thinking_id=thinking_id)
        meta = [thinking_meta] * len(padded)
    return padded, meta


def render_stats_line(text: str, cols: int) -> tuple[list[str], list[RowMeta]]:
    """Render a right-aligned quiet stats line with symmetric outer margin."""
    text_w = display_width(text)
    max_w = max(1, cols - CHAT_LEFT_PAD * 2)
    if text_w <= max_w:
        left_pad = cols - CHAT_LEFT_PAD - text_w
        return [" " * left_pad + text], [RowMeta(min_col=left_pad)]
    return render_pad_lines([text], max(1, cols - CHAT_LEFT_PAD))


def render_thinking_block(
    tui: InlineTUI,
    text: str,
    cols: int,
    *,
    thinking_id: int,
    collapsed: bool,
) -> tuple[list[str], list[RowMeta]]:
    """Render a collapsible reasoning block."""
    wrap_w = max(1, cols - CHAT_LEFT_PAD)
    style = f"{GRAY}{ITALIC}"
    if collapsed:
        return render_pad_lines(
            [tui._c(style, "Thinking...")], wrap_w, thinking_id=thinking_id
        )
    gray_lines = [tui._c(style, line) if line else "" for line in text.split("\n")]
    return render_pad_lines(gray_lines, wrap_w, thinking_id=thinking_id)


def _render_markdown_code(
    tui: InlineTUI,
    block: CodeBlock,
    cols: int,
    bid: str,
    *,
    id_prefix: str,
) -> tuple[list[str], list[RowMeta]]:
    now = tui._clock_fn()
    follow_tail = (id_prefix == "stream" and bid not in tui._code_unpinned) or (
        bid in tui._code_snap_bottom
    )
    c_lines, c_meta, clamped, max_scroll = render_code_block(
        block.code,
        lang=block.lang,
        width=cols,
        scroll_offset=tui._code_scrolls.get(bid, 0),
        copied=tui._is_block_copied(bid, now),
        use_color=tui._use_color,
        block_id=bid,
        follow_tail=follow_tail,
    )
    tui._code_snap_bottom.discard(bid)
    tui._store_block_state(bid, block.code, clamped, max_scroll)
    return c_lines, c_meta


def render_assistant_blocks(
    tui: InlineTUI,
    text: str,
    cols: int,
    *,
    id_prefix: str,
) -> tuple[list[str], list[RowMeta]]:
    """Expand assistant markdown into wrapped display lines and row metadata."""
    expanded: list[str] = []
    meta: list[RowMeta] = []
    wrap_w = max(1, cols - CHAT_LEFT_PAD)
    code_idx = 0

    for block in parse_markdown_blocks(text):
        match block:
            case ProseBlock():
                prose_lines = render_prose_lines(
                    block.text,
                    use_color=tui._use_color,
                    max_width=wrap_w,
                )
                p_lines, p_meta = _pad_prewrapped_lines(prose_lines)
                expanded.extend(p_lines)
                meta.extend(p_meta)
            case CodeBlock():
                bid = f"{id_prefix}:c{code_idx}"
                code_idx += 1
                c_lines, c_meta = _render_markdown_code(
                    tui, block, cols, bid, id_prefix=id_prefix
                )
                expanded.extend(c_lines)
                meta.extend(c_meta)
            case TableBlock():
                t_lines = render_table_lines(
                    block,
                    max_width=max(20, cols - CHAT_LEFT_PAD),
                    use_color=tui._use_color,
                )
                t_padded, t_meta = _pad_prewrapped_lines(t_lines)
                expanded.extend(t_padded)
                meta.extend(t_meta)

    return expanded, meta


def _render_tool_entry(
    tui: InlineTUI, entry: ChatEntry, cols: int
) -> tuple[list[str], list[RowMeta]]:
    now = tui._clock_fn()
    bid = f"t{entry.entry_id}"
    spin = SPINNER_FRAMES[tui._activity_tick % len(SPINNER_FRAMES)]
    is_running_active = (
        entry.tool_status == "running" and entry is tui._active_tool_entry
    )
    live_elapsed = (
        max(0.0, now - tui._active_tool_started_at)
        if is_running_active
        else entry.tool_elapsed
    )
    t_lines, t_meta, clamped, max_scroll, copy_txt = render_tool_block(
        name=entry.tool_name,
        arguments_raw=entry.tool_args,
        output=entry.tool_output,
        status=entry.tool_status or "ok",
        elapsed=live_elapsed,
        spinner_char=spin,
        width=cols,
        scroll_offset=tui._code_scrolls.get(bid, 0),
        copied=tui._is_block_copied(bid, now),
        use_color=tui._use_color,
        block_id=bid,
        # At the bottom, like a code block, until the user scrolls it up
        follow_tail=bid not in tui._code_unpinned,
        collapsed=entry.collapsed,
    )
    tui._store_block_state(bid, copy_txt, clamped, max_scroll)
    return t_lines, t_meta


def _render_context_entry(
    tui: InlineTUI, entry: ChatEntry, cols: int
) -> tuple[list[str], list[RowMeta]]:
    now = tui._clock_fn()
    bid = f"x{entry.entry_id}"
    x_lines, x_meta, clamped, max_scroll, copy_txt = render_context_panel(
        title=entry.title or "Context",
        body=entry.text,
        width=cols,
        scroll_offset=tui._code_scrolls.get(bid, 0),
        copied=tui._is_block_copied(bid, now),
        use_color=tui._use_color,
        block_id=bid,
        collapsed=entry.collapsed,
    )
    tui._store_block_state(bid, copy_txt, clamped, max_scroll)
    return x_lines, x_meta


def _render_chat_entry(
    tui: InlineTUI, entry: ChatEntry, cols: int, wrap_w: int
) -> tuple[list[str], list[RowMeta]]:
    if entry.kind == "user":
        u_lines = format_user_block(tui, entry.text, cols)
        return u_lines, [RowMeta()] * len(u_lines)
    if entry.kind == "thinking":
        return render_thinking_block(
            tui,
            entry.text,
            cols,
            thinking_id=entry.entry_id,
            collapsed=entry.collapsed,
        )
    if entry.kind == "assistant":
        return render_assistant_blocks(
            tui, entry.text, cols, id_prefix=f"e{entry.entry_id}"
        )
    if entry.kind == "tool":
        return _render_tool_entry(tui, entry, cols)
    if entry.kind == "context":
        return _render_context_entry(tui, entry, cols)
    if entry.kind == "stats":
        if not tui.config.show_turn_stats:
            return [], []
        return render_stats_line(entry.text, cols)
    return render_pad_lines([entry.text], wrap_w)


def _render_streaming_tail(
    tui: InlineTUI,
    cols: int,
    wrap_w: int,
    expanded: list[str],
    meta: list[RowMeta],
) -> None:
    if tui._streaming_reasoning:
        t_lines, t_meta = render_thinking_block(
            tui,
            tui._streaming_reasoning,
            cols,
            thinking_id=-1,
            collapsed=tui._streaming_thinking_collapsed,
        )
        expanded.extend(t_lines)
        meta.extend(t_meta)
        if tui._streaming_text or tui._streaming_tool_calls:
            expanded.append("")
            meta.append(_PAD_META)

    if tui._streaming_text:
        a_lines, a_meta = render_assistant_blocks(
            tui, tui._streaming_text, cols, id_prefix="stream"
        )
        _stamp_assistant_marker(tui, a_lines)
        expanded.extend(a_lines)
        meta.extend(a_meta)

    if tui._streaming_tool_calls:
        now = tui._clock_fn()
        spin = SPINNER_FRAMES[tui._activity_tick % len(SPINNER_FRAMES)]
        for idx, (t_name, t_args) in enumerate(tui._streaming_tool_calls):
            bid = f"stream:t{idx}"
            t_lines, t_meta, clamped, max_scroll, copy_txt = render_tool_block(
                name=t_name or "tool",
                arguments_raw=t_args,
                status="streaming",
                spinner_char=spin,
                width=cols,
                scroll_offset=tui._code_scrolls.get(bid, 0),
                copied=tui._is_block_copied(bid, now),
                use_color=tui._use_color,
                block_id=bid,
                follow_tail=(bid not in tui._code_unpinned),
                collapsed=(
                    tui.config.collapse_tools ^ (bid in tui._toggled_stream_tools)
                ),
            )
            tui._store_block_state(bid, copy_txt, clamped, max_scroll)
            expanded.extend(t_lines)
            meta.extend(t_meta)

    if tui._active_activity:
        spin = SPINNER_FRAMES[tui._activity_tick % len(SPINNER_FRAMES)]
        elapsed_s = max(0.0, tui._clock_fn() - tui._activity_started_at)
        act_txt = f"{tui._active_activity} ({format_elapsed(elapsed_s)})"
        line = f"{tui._c(CYAN, spin)} {tui._c(DIM, act_txt)}"
        if expanded and expanded[-1] != "":
            expanded.append("")
            meta.append(_PAD_META)
        act_lines, act_meta = render_pad_lines([line], wrap_w)
        expanded.extend(act_lines)
        meta.extend(act_meta)


def expand_chat_lines(
    tui: InlineTUI,
    cols: int,
    max_rows: int | None = None,
) -> tuple[list[str], list[RowMeta]]:
    """
    Expand the chat entries and the live streaming buffers for display.
    With max_rows only the newest entries are expanded, as many as it takes
    to fill that many rows: a frame shows the bottom of the chat, so the
    entries above it need not be rendered.
    """
    chunks: list[_Chunk] = []
    collected = 0
    for chunk in _iter_chat_chunks(tui, cols):
        if chunks and max_rows is not None and collected >= max_rows:
            break
        chunks.append(chunk)
        collected += len(chunk[1])
    return _join_chunks(chunks)


# An entry's index in the chat (the streaming tail comes after the last
# one), and its rendered rows
_Chunk = tuple[int, list[str], list[RowMeta]]


@dataclass(frozen=True, slots=True)
class ScrollAnchor:
    """Where the last row of a scrolled-up view is, to keep it on its text."""

    # The entry that row is in (the streaming tail after the last entry)
    entry_idx: int
    # The rows of that entry down to and including the last row of the view
    rows_down: int
    # The scroll offset the frame was drawn at
    offset: int


def _iter_chat_chunks(tui: InlineTUI, cols: int) -> Iterator[_Chunk]:
    """Render the streaming tail, then the chat entries, newest first."""
    wrap_w = max(1, cols - CHAT_LEFT_PAD)
    tail_lines: list[str] = []
    tail_meta: list[RowMeta] = []
    _render_streaming_tail(tui, cols, wrap_w, tail_lines, tail_meta)
    yield len(tui._chat_entries), tail_lines, tail_meta

    # Going up, the first assistant entry of a turn is its last one. It
    # carries the marker, unless the reply being streamed comes after it.
    seen_assistant = bool(tui._streaming_text)
    for idx in range(len(tui._chat_entries) - 1, -1, -1):
        entry = tui._chat_entries[idx]
        e_lines, e_meta = _render_chat_entry(tui, entry, cols, wrap_w)
        if entry.kind == "user":
            seen_assistant = False
        elif entry.kind == "assistant":
            if not seen_assistant:
                _stamp_assistant_marker(tui, e_lines)
            seen_assistant = True
        yield idx, e_lines, e_meta


def _join_chunks(chunks: list[_Chunk]) -> tuple[list[str], list[RowMeta]]:
    """Put chunks gathered newest first back in reading order."""
    expanded: list[str] = []
    meta: list[RowMeta] = []
    for _idx, c_lines, c_meta in reversed(chunks):
        expanded.extend(c_lines)
        meta.extend(c_meta)
    return expanded, meta


def _expand_anchored_chat(
    tui: InlineTUI, cols: int, chat_height: int
) -> tuple[list[str], list[RowMeta], list[_Chunk]]:
    """
    Expand the chat for a frame. Scrolled up, the view stays on the text it
    showed: rows added below it (a reply being streamed, new entries) raise
    the scroll offset by as many rows instead of pushing that text up.
    """
    anchor = tui._scroll_anchor if tui._scroll_offset > 0 else None
    if anchor is not None and anchor.entry_idx > len(tui._chat_entries):
        anchor = None
    rows_down = 0
    if anchor is not None:
        # Scrolled by the user since: the bottom of the view moved as much
        rows_down = anchor.rows_down - (tui._scroll_offset - anchor.offset)
    wanted = tui._scroll_offset + chat_height
    chunks: list[_Chunk] = []
    collected = 0
    for chunk in _iter_chat_chunks(tui, cols):
        idx = chunk[0]
        if (
            chunks
            and collected >= wanted
            and (anchor is None or idx < anchor.entry_idx)
        ):
            break
        chunks.append(chunk)
        collected += len(chunk[1])
        if anchor is not None and idx == anchor.entry_idx:
            # collected: the rows from the top of the anchor entry down
            new_offset = max(0, collected - rows_down)
            grown = new_offset - tui._scroll_offset
            if grown > 0:
                tui._new_output_below = True
            if tui._select_anchor is not None:
                tui._select_anchor += grown
            tui._scroll_offset = new_offset
            wanted = new_offset + chat_height
    lines, meta = _join_chunks(chunks)
    return lines, meta, chunks


def _record_scroll_anchor(tui: InlineTUI, chunks: list[_Chunk], total: int) -> None:
    """Remember which entry the last row of the view is in, and how far down."""
    tui._scroll_anchor = None
    if tui._scroll_offset <= 0:
        tui._new_output_below = False
        return
    end = total - tui._scroll_offset
    start = total
    for idx, c_lines, _c_meta in chunks:
        start -= len(c_lines)
        if start < end <= start + len(c_lines):
            tui._scroll_anchor = ScrollAnchor(idx, end - start, tui._scroll_offset)
            return


def _recent_sessions(tui: InlineTUI) -> list[SessionSummary]:
    """
    The saved sessions offered as completions. Listing them reads every
    session file, so the list is kept for a second instead of being read
    again by each frame drawn while the prompt holds /resume.
    """
    now = time.monotonic()
    if tui._sessions_dir is not None and now - tui._sessions_listed_at >= 1.0:
        tui._listed_sessions = list_sessions(
            tui._sessions_dir,
            workspace=tui.config.workspace,
            all_workspaces=False,
        ) or list_sessions(tui._sessions_dir, all_workspaces=True)
        tui._sessions_listed_at = now
    return tui._listed_sessions


def active_completions(tui: InlineTUI) -> list[CompletionItem]:
    """Compute slash-command completions for the current prompt text."""
    menu = tui._completion_menu
    menu.follow(tui._prompt.text)
    if menu.dismissed or not tui._prompt.text.startswith("/"):
        return []
    sessions: list[SessionSummary] | None = None
    if tui._sessions_dir is not None and tui._prompt.text.lower().startswith(
        ("/resume ", "/sessions ")
    ):
        sessions = _recent_sessions(tui)
    return get_completions(
        tui._prompt.text,
        models=tui.models,
        router_mode=(tui.server.mode == "router"),
        server_label=tui.server.display_label,
        thinking_caps=tui.thinking_caps,
        tree=tui._tree,
        sessions=sessions,
        skills=tui._skills.skills,
    )


def _status_thinking_parts(tui: InlineTUI) -> list[str]:
    caps = tui.thinking_caps
    if caps.supports_thinking is False:
        return []
    eff_enabled = (
        tui.config.thinking_enabled
        if tui.config.thinking_enabled is not None
        else caps.default_enabled
    )
    eff_level = tui.config.thinking_effort or caps.default_effort
    parts: list[str] = []
    if eff_enabled is False:
        parts.append(tui._c(DIM, "think:off"))
    elif eff_level:
        parts.append(tui._c(CYAN, f"think:{eff_level}"))
    elif eff_enabled is True:
        parts.append(tui._c(CYAN, "think:on"))
    return parts


def _status_model_section(tui: InlineTUI, sep: str) -> str:
    model_label = tui.active_model or "(no model)"
    model_head = tui._c(f"{CYAN}{BOLD}", model_label)
    parts = [model_head, *_status_thinking_parts(tui)]
    if not tui._tools_enabled:
        parts.append(tui._c(YELLOW, "tools:off"))
    elif tui._read_only:
        parts.append(tui._c(YELLOW, "read-only"))
    if tui.config.temperature is not None:
        parts.append(tui._c(DIM, f"temp:{tui.config.temperature:g}"))
    if tui.config.max_tokens is not None:
        parts.append(tui._c(DIM, f"max:{tui.config.max_tokens}"))
    return sep.join(parts)


def _status_perf_section(tui: InlineTUI, sep: str) -> str:
    perf_parts: list[str] = []
    if tui.last_prompt_per_sec:
        perf_parts.append(tui._c(MAGENTA, f"pp {tui.last_prompt_per_sec:.1f} tok/s"))
    if tui.last_tok_per_sec:
        perf_parts.append(tui._c(GREEN, f"tg {tui.last_tok_per_sec:.1f} tok/s"))
    return sep.join(perf_parts)


def _prompt_notice(tui: InlineTUI) -> str:
    notice_parts: list[str] = []
    if tui._tree.has_history() and (
        tui._tree.branch_count() > 1 or tui._tree.current_id != tui._tree.latest_id
    ):
        notice_parts.append(f"tree:#{tui._tree.current_id}")
    if tui._scroll_offset > 0:
        new_output = " • new output" if tui._new_output_below else ""
        notice_parts.append(f"↑{tui._scroll_offset}{new_output} (Ctrl+End)")
    if tui._status_note:
        notice_parts.append(tui._status_note)
    elif tui._hint_notice:
        notice_parts.append(tui._hint_notice)
    if tui._pending_prompts and (
        not tui._status_note or "queued" not in tui._status_note
    ):
        notice_parts.append(f"{len(tui._pending_prompts)} queued")
    return " • ".join(notice_parts)


def build_status_bar(tui: InlineTUI) -> StatusBar:
    """What the status bar at the bottom of the footer shows."""
    sep = tui._c(DIM, " • ")
    with tui._render_lock:
        git_info = tui._git_info
    return StatusBar(
        workspace=tui.config.workspace,
        git=git_info,
        model_section=_status_model_section(tui, sep),
        perf_section=_status_perf_section(tui, sep),
        used_tokens=tui.last_total_tokens,
        n_ctx=tui.n_ctx,
        compact_threshold=tui.config.compact_threshold,
    )


def render_frame(
    tui: InlineTUI,
    bottom_lines: list[str],
    c_row: int,
    c_col: int,
    menu_lines: Sequence[str] = (),
    *,
    bottom_meta: Sequence[RowMeta] | None = None,
) -> None:
    """
    Render and flush a full terminal frame safely under the render lock.
    menu_lines are drawn over the bottom of the chat, so showing them does
    not move the chat.
    """
    with tui._render_lock:
        cols, rows = tui._get_size()
        chat_height = max(0, max(1, rows) - len(bottom_lines))
        chunks: list[_Chunk] = []
        if chat_height:
            wrapped_chat, chat_meta, chunks = _expand_anchored_chat(
                tui, cols, chat_height
            )
        else:
            wrapped_chat, chat_meta = [], []
        tui._chat_height = chat_height
        selection = tui._selection
        if selection is not None and tui._select_anchor is not None and chat_height:
            # The start stays on its text: its row follows the scrolling,
            # and what shows is the part of the selection still on screen
            max_scroll = max(0, len(wrapped_chat) - chat_height)
            above_bottom = tui._select_anchor - min(tui._scroll_offset, max_scroll)
            tui._selection = replace(
                selection, start_row=chat_height - 1 - above_bottom
            )
            selection = clip_selection_start(tui._selection, chat_height - 1, cols)
        frame, offset, plain_rows, frame_meta = render_full_screen(
            wrapped_chat,
            bottom_lines,
            bottom_cursor_row=c_row,
            bottom_cursor_col=c_col,
            cols=cols,
            rows=rows,
            scroll_offset=tui._scroll_offset,
            selection=selection,
            chat_meta=chat_meta,
            bottom_meta=list(bottom_meta) if bottom_meta is not None else None,
            overlay=overlay_frame(tui, cols, chat_height)
            or _menu_overlay(menu_lines, chat_height),
        )
        tui._scroll_offset = offset
        _record_scroll_anchor(tui, chunks, len(wrapped_chat))
        tui._last_frame_plain = plain_rows
        tui._last_frame_meta = frame_meta
        tui.out.write(frame)
        tui.out.flush()


def _menu_overlay(menu_lines: Sequence[str], chat_height: int) -> Overlay | None:
    """
    The slash-command menu on the last rows of the chat, just above the
    prompt box. Its rows can't be selected, as the chat under them is hidden.
    """
    if not menu_lines:
        return None
    hidden = RowMeta(min_col=1, max_col=0)
    return Overlay(
        list(menu_lines),
        [hidden] * len(menu_lines),
        top=chat_height - len(menu_lines),
        left=0,
        keep_cursor=True,
    )


def _ghost_text(tui: InlineTUI, items: list[CompletionItem]) -> str:
    """
    The rest of the highlighted completion, drawn dimmed after the cursor;
    after a command and a space, its arguments, such as "[id|#]".
    """
    text = tui._prompt.text
    if tui._prompt.cursor != len(text):
        return ""
    if awaits_argument(text):
        return argument_hint(text) if text.endswith(" ") else ""
    idx = tui._completion_menu.selected(items)
    if idx is None:
        return ""
    cand = items[idx].insert_text
    if len(cand) > len(text) and cand.lower().startswith(text.lower()):
        return cand[len(text) :]
    return ""


def draw_footer(tui: InlineTUI) -> None:
    """Refresh git status, then draw the footer under the chat: todo list,
    command menu, prompt box and status bar, top to bottom."""
    tui._refresh_git_info()
    cols, rows = tui._get_size()
    use_color = tui._use_color
    with tui._render_lock:
        todos_snap = list(tui._todos)
        todos_collapsed = tui._todos_collapsed
        spin = SPINNER_FRAMES[tui._activity_tick % len(SPINNER_FRAMES)]
        is_active = tui._active_activity is not None

    todo_lines, todo_metas = render_todo_list(
        todos_snap,
        width=cols,
        max_visible=max(2, min(8, rows // 4)),
        spinner_char=spin,
        active=is_active,
        use_color=use_color,
        collapsed=todos_collapsed,
    )
    items = active_completions(tui)
    menu_lines = render_command_menu(
        items,
        tui._completion_menu.selected(items),
        width=cols,
        use_color=use_color,
    )
    box_lines, box_row, c_col = render_prompt_box(
        tui._prompt,
        width=cols,
        max_rows=max(1, min(6, rows // 3)),
        notice=_prompt_notice(tui),
        ghost_text=_ghost_text(tui, items),
        use_color=use_color,
    )
    status_lines = render_status_bar(
        tui._build_status_bar(), width=cols, use_color=use_color
    )
    lines = [*todo_lines, *box_lines, *status_lines]
    bottom_meta = [
        *todo_metas,
        *(RowMeta() for _ in box_lines),
        *(RowMeta() for _ in status_lines),
    ]
    c_row = len(todo_lines) + box_row
    tui._render_frame(lines, c_row, c_col, menu_lines, bottom_meta=bottom_meta)


def finalize_stream_code_blocks(
    tui: InlineTUI,
    entry_id: int | None,
    assistant_text: str,
) -> None:
    """Promote unpinned stream code-block scroll offsets to finalized entry IDs."""
    with tui._render_lock:
        if entry_id is not None and assistant_text:
            n_blocks = sum(
                1
                for b in parse_markdown_blocks(assistant_text)
                if isinstance(b, CodeBlock)
            )
            for idx in range(n_blocks):
                s_key = f"stream:c{idx}"
                e_key = f"e{entry_id}:c{idx}"
                if s_key in tui._code_unpinned:
                    tui._code_scrolls[e_key] = tui._code_scrolls.pop(s_key, 0)
                else:
                    tui._code_scrolls.pop(s_key, None)
                    tui._code_snap_bottom.add(e_key)
        for store in (
            tui._code_scrolls,
            tui._code_max_scrolls,
            tui._code_contents,
        ):
            for key in [k for k in store if k.startswith("stream:")]:
                del store[key]
        tui._code_unpinned = {
            k for k in tui._code_unpinned if not k.startswith("stream:")
        }
