"""
Boxes drawn over the chat, such as info panels and pickers, and the key
loop that runs while one is open. The chat and the footer keep drawing
under an open box, so output from background threads stays live.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from potagent.ui.ansi import display_width, strip_ansi
from potagent.ui.panels import render_info_panel
from potagent.ui.screen import Overlay, place_overlay
from potagent.ui.selection import RowMeta

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI

# Reads the next key as (kind, value), waiting for one
KeyReader = Callable[[], tuple[str, str]]

# The copy button of an info panel copies tui._code_contents[PANEL_BLOCK_ID].
PANEL_BLOCK_ID = "panel"
MAX_BOX_WIDTH = 100
# Room left around the box, so the chat still shows on every side
BOX_MARGIN_COLS = 2
BOX_MARGIN_ROWS = 1


class OverlayBox(Protocol):
    """What a box needs to be shown with run_overlay."""

    def render(
        self, width: int, height: int, use_color: bool
    ) -> tuple[list[str], list[RowMeta], tuple[int, int] | None]:
        """
        The box rows, at most width cells wide and height rows tall; one
        RowMeta per row, in the box's own columns; and the cursor as a
        (row, col) in the box, or None to hide it.
        """
        ...

    def handle_key(self, kind: str, val: str) -> bool | None:
        """True to confirm the box, False to close it, None to keep it open."""
        ...

    def scroll(self, delta: int) -> None:
        """Scroll by delta rows, towards the end when delta is positive."""
        ...


def _box_width(cols: int) -> int:
    """The most columns a box may take on a screen cols wide."""
    return max(1, min(cols - 2 * BOX_MARGIN_COLS, MAX_BOX_WIDTH))


def panel_text_width(cols: int) -> int:
    """The widest line an info panel shows without wrapping it."""
    # The borders and the space inside each take four columns.
    return max(1, _box_width(cols) - 4)


def overlay_frame(tui: InlineTUI, cols: int, chat_height: int) -> Overlay | None:
    """
    The open box, sized and placed over the chat, or None when no box is
    open or the chat has no rows to show it on. Also records where the box
    is, for the mouse.
    """
    box = tui._overlay
    tui._overlay_rect = None
    if box is None or chat_height <= 0:
        return None
    width = _box_width(cols)
    height = max(1, chat_height - 2 * BOX_MARGIN_ROWS)
    lines, metas, cursor = box.render(width, height, tui._use_color)
    box_w = max((display_width(line) for line in lines), default=0)
    top, left = place_overlay(len(lines), box_w, cols, chat_height)
    tui._overlay_rect = (top, left, len(lines), box_w)
    return Overlay(lines, metas, top, left, cursor)


def run_overlay(tui: InlineTUI, box: OverlayBox, next_key: KeyReader) -> bool:
    """Show box over the chat until it is confirmed (True) or closed (False)."""
    with tui._render_lock:
        tui._overlay = box
        tui._selection = None
        tui._selecting = False
    try:
        while True:
            tui._draw_footer()
            kind, val = next_key()
            if kind in ("eof", "ctrl+c", "ctrl+d"):
                return False
            if kind == "mouse":
                tui._handle_mouse(val)
                continue
            if kind == "resize":
                tui._selection = None
                continue
            if kind == "tick":
                continue

            with tui._render_lock:
                tui._selection = None
                tui._selecting = False
                tui._hint_notice = None
                decision = box.handle_key(kind, val)
            if decision is not None:
                return decision
    finally:
        with tui._render_lock:
            tui._overlay = None
            tui._overlay_rect = None
            # A selection made in the box would otherwise stay on the chat.
            tui._selection = None
            tui._selecting = False


class InfoPanel:
    """
    Text in a scrollable box over the chat, such as the output of /config.
    Esc, q and Enter close it. copied tells whether its [ Copy ] button was
    just clicked.
    """

    def __init__(
        self, title: str, body: str, *, copied: Callable[[], bool] = lambda: False
    ) -> None:
        self.title = title
        self.body = body
        self.offset = 0
        self._copied = copied
        # Known once the panel is drawn: how far it scrolls, and how many
        # rows a page is (the rows shown, less one to keep for context).
        self._max_scroll = 0
        self._page = 1

    def render(
        self, width: int, height: int, use_color: bool
    ) -> tuple[list[str], list[RowMeta], tuple[int, int] | None]:
        lines, metas, self.offset, self._max_scroll = render_info_panel(
            self.title,
            self.body,
            width=width,
            height=height,
            scroll_offset=self.offset,
            copied=self._copied(),
            use_color=use_color,
            block_id=PANEL_BLOCK_ID,
        )
        self._page = max(1, len(lines) - 3)
        return lines, metas, None

    def handle_key(self, kind: str, val: str) -> bool | None:
        if kind in ("esc", "enter") or (kind == "char" and val == "q"):
            return False
        if kind == "home":
            self.offset = 0
        elif kind == "end":
            self.offset = self._max_scroll
        else:
            steps = {
                "up": -1,
                "down": 1,
                "page_up": -self._page,
                "page_down": self._page,
            }
            self.scroll(steps.get(kind, 0))
        return None

    def scroll(self, delta: int) -> None:
        self.offset = max(0, min(self.offset + delta, self._max_scroll))


def show_panel(tui: InlineTUI, title: str, body: str, next_key: KeyReader) -> None:
    """Show body in a scrollable panel over the chat until it is closed."""
    # The [ Copy ] button copies the text without its colours.
    tui._code_contents[PANEL_BLOCK_ID] = strip_ansi(body)
    panel = InfoPanel(
        title,
        body,
        copied=lambda: tui._is_block_copied(PANEL_BLOCK_ID, tui._clock_fn()),
    )
    try:
        run_overlay(tui, panel, next_key)
    finally:
        tui._code_contents.pop(PANEL_BLOCK_ID, None)


# The picker rows other than the matches: the top border, the filter, the
# divider under it and the bottom border.
PICKER_FRAME_ROWS = 4


class PickerOverlay:
    """
    A filterable list over the chat, such as the /resume picker. Enter
    picks the selected row, Esc closes the box, typing filters the list,
    and on_tab, when given, runs on Tab.
    """

    def __init__(
        self,
        picker: Any,
        render_fn: Callable[..., tuple[list[str], int, int]],
        *,
        max_visible: int = 12,
        on_tab: Callable[[], None] | None = None,
    ) -> None:
        self.picker = picker
        self._render_fn = render_fn
        self._max_visible = max_visible
        self._on_tab = on_tab
        # Known once the picker is drawn: how many matches a page shows
        self._page = 1

    def render(
        self, width: int, height: int, use_color: bool
    ) -> tuple[list[str], list[RowMeta], tuple[int, int] | None]:
        visible = max(1, min(self._max_visible, height - PICKER_FRAME_ROWS))
        lines, c_row, c_col = self._render_fn(
            self.picker, width=width, max_visible=visible, use_color=use_color
        )
        self._page = visible
        box_w = max((display_width(line) for line in lines), default=0)
        # Text can be selected on the filter row and the matches, but not on
        # the borders and the divider.
        border = RowMeta(min_col=1, max_col=0)
        body = RowMeta(min_col=2, max_col=box_w - 3)
        frame_rows = {0, 2, len(lines) - 1}
        metas = [border if i in frame_rows else body for i in range(len(lines))]
        return lines, metas, (c_row, c_col)

    def handle_key(self, kind: str, val: str) -> bool | None:
        picker = self.picker
        if kind == "esc":
            return False
        if kind == "enter":
            return True
        if kind == "up":
            picker.move(-1)
        elif kind == "down":
            picker.move(1)
        elif kind == "page_up":
            picker.jump(-self._page)
        elif kind == "page_down":
            picker.jump(self._page)
        elif kind == "tab" and self._on_tab is not None:
            self._on_tab()
        elif kind == "backspace" and picker.query:
            picker.set_query(picker.query[:-1])
        elif kind == "ctrl+u":
            picker.set_query("")
        elif kind in ("char", "paste"):
            picker.set_query(picker.query + val.replace("\n", ""))
        return None

    def scroll(self, delta: int) -> None:
        self.picker.jump(delta)
