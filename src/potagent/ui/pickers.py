"""Filterable modal picker state models and boxed picker renderers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from potagent.providers.models import sort_models
from potagent.providers.types import ModelInfo
from potagent.sessions import SessionSummary, format_relative_time
from potagent.tree import TreeRow
from potagent.ui.ansi import (
    ASSISTANT_MARKER,
    BOLD,
    CYAN,
    DIM,
    GRAY,
    GREEN,
    RESET,
    USER_MARKER,
    YELLOW,
    display_width,
    pad_display,
    truncate_display,
)
from potagent.ui.box import box_bottom, box_top


def tree_node_icon(kind: str) -> str:
    """Return display glyph for a conversation tree node kind."""
    if kind == "root":
        return "○"
    if kind == "user":
        return USER_MARKER
    if kind == "compaction":
        return "◇"
    return ASSISTANT_MARKER


class _PickerStateBase:
    """Shared cyclic navigation and clamped selection for filterable pickers."""

    selected_idx: int

    def filtered(self) -> Sequence[Any]:
        raise NotImplementedError

    def move(self, delta: int) -> None:
        matches = self.filtered()
        if not matches:
            self.selected_idx = 0
            return
        self.selected_idx = (self.selected_idx + delta) % len(matches)

    def jump(self, delta: int) -> None:
        """Move the selection by delta, stopping at the first and last match."""
        last = max(0, len(self.filtered()) - 1)
        self.selected_idx = max(0, min(self.selected_idx + delta, last))

    def _selected_match(self) -> Any | None:
        matches = self.filtered()
        if not matches:
            return None
        idx = max(0, min(self.selected_idx, len(matches) - 1))
        return matches[idx]


@dataclass
class ModelPickerState(_PickerStateBase):
    """State for the /model selector."""

    models: list[ModelInfo]
    active_model: str | None = None
    server_label: str = ""
    query: str = ""
    selected_idx: int = 0

    def __post_init__(self) -> None:
        self.models = sort_models(self.models)
        if self.active_model:
            for i, m in enumerate(self.models):
                if m.id == self.active_model:
                    self.selected_idx = i
                    break

    def filtered(self) -> list[ModelInfo]:
        needle = self.query.strip().lower()
        if not needle:
            return self.models
        return [m for m in self.models if needle in m.id.lower()]

    def set_query(self, query: str) -> None:
        self.query = query
        matches = self.filtered()
        if not matches:
            self.selected_idx = 0
        elif self.active_model:
            self.selected_idx = next(
                (i for i, m in enumerate(matches) if m.id == self.active_model),
                0,
            )
        else:
            self.selected_idx = 0

    def selected_id(self) -> str | None:
        match = self._selected_match()
        return match.id if match is not None else None


@dataclass
class TreePickerState(_PickerStateBase):
    """State for the /tree conversation branch navigator."""

    rows: list[TreeRow]
    query: str = ""
    selected_idx: int = 0

    def __post_init__(self) -> None:
        for i, row in enumerate(self.rows):
            if row.is_current:
                self.selected_idx = i
                return
        if self.rows:
            self.selected_idx = len(self.rows) - 1

    def filtered(self) -> list[TreeRow]:
        needle = self.query.strip().lower()
        if not needle:
            return self.rows
        return [
            r
            for r in self.rows
            if (
                needle in f"#{r.node.id}"
                or needle in r.node.summary.lower()
                or needle in r.node.user_text.lower()
                or needle in r.node.kind
                or needle in (r.node.model or "").lower()
            )
        ]

    def set_query(self, query: str) -> None:
        self.query = query
        matches = self.filtered()
        if not matches:
            self.selected_idx = 0
            return
        self.selected_idx = next(
            (i for i, r in enumerate(matches) if r.is_current),
            0,
        )

    def selected_id(self) -> int | None:
        match = self._selected_match()
        return match.node.id if match is not None else None


@dataclass
class SessionPickerState(_PickerStateBase):
    """State for the /resume saved-session selector."""

    sessions: list[SessionSummary]
    active_session_id: str | None = None
    all_workspaces: bool = False
    query: str = ""
    selected_idx: int = 0

    def __post_init__(self) -> None:
        self._snap_selection()

    def _snap_selection(self) -> None:
        matches = self.filtered()
        if not matches:
            self.selected_idx = 0
            return
        if self.active_session_id:
            for i, s in enumerate(matches):
                if s.id == self.active_session_id:
                    self.selected_idx = i
                    return
        self.selected_idx = 0

    def filtered(self) -> list[SessionSummary]:
        needle = self.query.strip().lower()
        if not needle:
            return self.sessions
        return [
            s
            for s in self.sessions
            if (
                needle in s.id.lower()
                or needle in (s.model or "").lower()
                or needle in s.workspace.lower()
            )
        ]

    def set_query(self, query: str) -> None:
        self.query = query
        self._snap_selection()

    def set_sessions(
        self, sessions: list[SessionSummary], *, all_workspaces: bool
    ) -> None:
        self.sessions = sessions
        self.all_workspaces = all_workspaces
        self._snap_selection()

    def selected_session(self) -> SessionSummary | None:
        return self._selected_match()


def _render_picker_box(
    *,
    title: str,
    query: str,
    matches: Sequence[Any],
    selected_idx: int,
    empty_label: str,
    hint_text: str,
    format_row: Callable[[Any, bool, int], str],
    width: int,
    max_visible: int,
    use_color: bool,
) -> tuple[list[str], int, int]:
    box_w = max(32, width)
    inner_w = box_w - 4

    border_c = GRAY if use_color else ""
    title_c = f"{CYAN}{BOLD}" if use_color else ""
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""

    top = box_top(f"{title_c}{title}{rst}", box_w, use_color=use_color)
    divider = f"{border_c}├{'─' * (box_w - 2)}┤{rst}"
    # The keys go in the bottom border, cut short on a narrow box.
    hint = truncate_display(hint_text, box_w - 4)
    bottom = box_bottom(box_w, hint=hint, use_color=use_color)

    filter_prefix = "Filter: "
    q_vis = truncate_display(query, max(1, inner_w - len(filter_prefix) - 1))
    filter_row_txt = f"{dim_c}{filter_prefix}{rst}{q_vis}"
    filter_line = (
        f"{border_c}│{rst} {pad_display(filter_row_txt, inner_w)} {border_c}│{rst}"
    )

    lines = [top, filter_line, divider]
    if not matches:
        empty = pad_display(f"{dim_c}{empty_label}{rst}", inner_w)
        lines.append(f"{border_c}│{rst} {empty} {border_c}│{rst}")
    else:
        sel = max(0, min(selected_idx, len(matches) - 1))
        if len(matches) > max_visible:
            half = max_visible // 2
            start = max(0, min(sel - half, len(matches) - max_visible))
            end = start + max_visible
        else:
            start, end = 0, len(matches)
        for idx in range(start, end):
            row_content = format_row(matches[idx], idx == sel, inner_w)
            lines.append(
                f"{border_c}│{rst} {pad_display(row_content, inner_w)} {border_c}│{rst}"
            )

    lines.append(bottom)
    cursor_col = min(box_w - 2, 3 + len(filter_prefix) + display_width(q_vis))
    return lines, 1, cursor_col


def render_model_picker(
    state: ModelPickerState,
    *,
    width: int,
    max_visible: int = 10,
    use_color: bool = True,
) -> tuple[list[str], int, int]:
    """Render boxed model picker and return (lines, cursor_row, cursor_col)."""
    dim_c = DIM if use_color else ""
    sel_c = BOLD if use_color else ""
    rst = RESET if use_color else ""

    def _fmt(m: ModelInfo, is_sel: bool, inner_w: int) -> str:
        # The highlighted row is marked like the user's messages; the model
        # in use gets a check mark, a green name and "current" in its badge.
        is_current = bool(state.active_model and m.id == state.active_model)
        if not is_sel:
            pointer = " "
        elif use_color:
            pointer = f"{BOLD}{CYAN}{USER_MARKER}{rst}"
        else:
            pointer = USER_MARKER
        if not is_current:
            check = " "
        elif use_color:
            check = f"{GREEN}✓{rst}"
        else:
            check = "✓"
        ctx = f" | ctx {m.n_ctx:,}" if m.n_ctx else ""
        current = "current · " if is_current else ""
        badge_plain = f"[{current}{m.status}{ctx}]"
        if use_color:
            if m.status == "loaded":
                badge_c = GREEN
            elif m.status in ("loading", "sleeping"):
                badge_c = YELLOW
            else:
                badge_c = dim_c
            badge = f"{badge_c}{badge_plain}{rst}"
        else:
            badge = badge_plain
        right_plain = badge_plain
        right_rendered = badge
        if state.server_label:
            lbl_w = display_width(state.server_label)
            if inner_w - 5 - lbl_w - 1 - display_width(badge_plain) >= 6:
                lbl_s = (
                    f"{dim_c}{state.server_label}{rst}"
                    if use_color
                    else state.server_label
                )
                right_plain = f"{state.server_label} {badge_plain}"
                right_rendered = f"{lbl_s} {badge}"
        mid = truncate_display(m.id, max(6, inner_w - 5 - display_width(right_plain)))
        if is_sel:
            id_rendered = f"{sel_c}{CYAN}{mid}{rst}" if use_color else mid
        elif is_current and use_color:
            id_rendered = f"{GREEN}{mid}{rst}"
        else:
            id_rendered = mid
        left_part = f"{pointer} {check} {id_rendered}"
        space = max(1, inner_w - display_width(left_part) - display_width(right_plain))
        return f"{left_part}{' ' * space}{right_rendered}"

    return _render_picker_box(
        title=" Select Model ",
        query=state.query,
        matches=state.filtered(),
        selected_idx=state.selected_idx,
        empty_label="(no matching models)",
        hint_text=" ↑/↓ navigate • type to filter • Enter select & load • Esc cancel ",
        format_row=_fmt,
        width=width,
        max_visible=max_visible,
        use_color=use_color,
    )


def render_tree_picker(
    state: TreePickerState,
    *,
    width: int,
    max_visible: int = 12,
    use_color: bool = True,
) -> tuple[list[str], int, int]:
    """Render boxed /tree selector and return (lines, cursor_row, cursor_col)."""
    border_c = GRAY if use_color else ""
    dim_c = DIM if use_color else ""
    sel_c = BOLD if use_color else ""
    rst = RESET if use_color else ""
    filtering = bool(state.query.strip())

    def _fmt(row: TreeRow, is_sel: bool, inner_w: int) -> str:
        node = row.node
        pointer = (f"{CYAN}>{rst}" if use_color else ">") if is_sel else " "
        star = (f"{GREEN}*{rst}" if use_color else "*") if row.is_current else " "

        badge_parts: list[str] = []
        if row.is_current:
            badge_parts.append("current")
        if node.tool_count:
            badge_parts.append(
                "1 tool" if node.tool_count == 1 else f"{node.tool_count} tools"
            )
        if node.total_tokens:
            badge_parts.append(f"{node.total_tokens:,} tok")
        badge_plain = f"[{' · '.join(badge_parts)}]" if badge_parts else ""
        if use_color and badge_plain:
            badge = f"{GREEN if row.is_current else dim_c}{badge_plain}{rst}"
        else:
            badge = badge_plain

        raw_conn = "" if filtering else row.connector
        max_conn_w = max(0, inner_w // 3)
        if display_width(raw_conn) > max_conn_w:
            raw_conn = truncate_display(raw_conn, max_conn_w, suffix="… ")
        icon = tree_node_icon(node.kind)
        prefix_plain = f"{raw_conn}{icon} #{node.id} "

        badge_reserve = (len(badge_plain) + 1) if badge_plain else 0
        avail_sum = max(4, inner_w - 4 - display_width(prefix_plain) - badge_reserve)
        summary_vis = truncate_display(node.summary, avail_sum)

        if use_color:
            conn_s = f"{border_c}{raw_conn}{rst}" if raw_conn else ""
            if node.kind == "user":
                icon_s = f"{CYAN}{icon}{rst}"
            elif node.kind == "assistant":
                icon_s = f"{GREEN}{icon}{rst}"
            else:
                icon_s = f"{YELLOW}{icon}{rst}"
            id_s = f"{dim_c}#{node.id}{rst}"
            if is_sel:
                sum_s = f"{sel_c}{summary_vis}{rst}"
            elif row.on_active_path:
                sum_s = summary_vis
            else:
                sum_s = f"{dim_c}{summary_vis}{rst}"
            body = f"{conn_s}{icon_s} {id_s} {sum_s}"
        else:
            body = f"{prefix_plain}{summary_vis}"

        left_part = f"{pointer} {star} {body}"
        space = max(1, inner_w - display_width(left_part) - display_width(badge_plain))
        return f"{left_part}{' ' * space}{badge}" if badge_plain else left_part

    return _render_picker_box(
        title=" Conversation Tree ",
        query=state.query,
        matches=state.filtered(),
        selected_idx=state.selected_idx,
        empty_label="(no matching nodes)",
        hint_text=(
            " ↑/↓ navigate • type to filter • Enter jump (user=edit prompt) • "
            "Esc cancel "
        ),
        format_row=_fmt,
        width=width,
        max_visible=max_visible,
        use_color=use_color,
    )


def render_session_picker(
    state: SessionPickerState,
    *,
    width: int,
    max_visible: int = 12,
    use_color: bool = True,
) -> tuple[list[str], int, int]:
    """Render boxed /resume session picker and return (lines, row, col)."""
    dim_c = DIM if use_color else ""
    sel_c = BOLD if use_color else ""
    rst = RESET if use_color else ""

    def _fmt(s: SessionSummary, is_sel: bool, inner_w: int) -> str:
        is_active = bool(state.active_session_id and s.id == state.active_session_id)
        pointer = (f"{CYAN}>{rst}" if use_color else ">") if is_sel else " "
        star = (f"{GREEN}*{rst}" if use_color else "*") if is_active else " "

        turns = "1 turn" if s.turn_count == 1 else f"{s.turn_count} turns"
        badge_parts = [turns, format_relative_time(s.updated_at)]
        if s.branch_count > 1:
            badge_parts.append(f"{s.branch_count} branches")
        if s.model:
            badge_parts.append(truncate_display(s.model, 18))
        if state.all_workspaces and s.workspace:
            ws_name = Path(s.workspace).name or s.workspace
            badge_parts.append(truncate_display(ws_name, 16))
        short_id = s.id[:8]
        max_badge_w = max(4, inner_w - 5 - len(short_id) - 1)
        badge_plain = f"[{' · '.join(badge_parts)}]"
        if display_width(badge_plain) > max_badge_w:
            badge_plain = truncate_display(badge_plain, max_badge_w)
            if max_badge_w >= 2 and not badge_plain.endswith("]"):
                badge_plain = badge_plain[:-1] + "]"

        if use_color:
            badge = f"{GREEN if is_active else dim_c}{badge_plain}{rst}"
            id_s = (
                f"{sel_c}{CYAN}{short_id}{rst}" if is_sel else f"{dim_c}{short_id}{rst}"
            )
            left_part = f"{pointer} {star} {id_s}"
        else:
            badge = badge_plain
            left_part = f"{pointer} {star} {short_id}"

        space = max(1, inner_w - display_width(left_part) - display_width(badge_plain))
        return f"{left_part}{' ' * space}{badge}"

    title = (
        " Resume Session (all workspaces) "
        if state.all_workspaces
        else " Resume Session "
    )
    return _render_picker_box(
        title=title,
        query=state.query,
        matches=state.filtered(),
        selected_idx=state.selected_idx,
        empty_label="(no saved sessions)",
        hint_text=(
            " ↑/↓ navigate • type to filter • Tab all/workspace • "
            "Enter resume • Esc cancel "
        ),
        format_row=_fmt,
        width=width,
        max_visible=max_visible,
        use_color=use_color,
    )
