"""Tests for boxes drawn over the chat and the key loop that runs them."""

from __future__ import annotations

import io
import threading
from collections.abc import Callable

import pytest

from potagent.config import Config
from potagent.providers.llamacpp.client import LlamaClient
from potagent.tui.app import InlineTUI
from potagent.tui.overlays.base import (
    PANEL_BLOCK_ID,
    InfoPanel,
    run_overlay,
    show_panel,
)
from potagent.ui.screen import HIDE_CURSOR, SHOW_CURSOR
from potagent.ui.selection import RowMeta
from test.providers.llamacpp.test_client import _mock_server

_BOX_ROWS = ["╭──────╮", "│ box  │", "╰──────╯"]


class _FakeBox:
    """A three-row box that records the keys and scrolling it gets."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.scrolled: list[int] = []

    def render(
        self, width: int, height: int, use_color: bool
    ) -> tuple[list[str], list[RowMeta], tuple[int, int] | None]:
        border = RowMeta(min_col=1, max_col=0)
        return list(_BOX_ROWS), [border, RowMeta(min_col=2, max_col=5), border], None

    def handle_key(self, kind: str, val: str) -> bool | None:
        self.keys.append(kind)
        return {"esc": False, "enter": True}.get(kind)

    def scroll(self, delta: int) -> None:
        self.scrolled.append(delta)


def _make_tui(url: str, copied: list[str] | None = None) -> InlineTUI:
    client = LlamaClient(url)
    sink = copied if copied is not None else []
    tui = InlineTUI(
        config=Config(server_url=url),
        client=client,
        server=client.detect_server(),
        models=client.list_models(),
        active_model="model-a",
        n_ctx=32768,
        out=io.StringIO(),
        size_fn=lambda: (100, 24),
        clipboard_fn=sink.append,
    )
    for i in range(40):
        tui._append_chat(f"chat line {i}")
    return tui


def _keys(*keys: tuple[str, str]) -> Callable[[], tuple[str, str]]:
    queue = list(keys)
    return lambda: queue.pop(0) if queue else ("eof", "")


def _box_row(tui: InlineTUI) -> int:
    """The screen row of the box's middle row in the last frame."""
    return next(i for i, row in enumerate(tui._last_frame_plain) if "│ box  │" in row)


@pytest.mark.parametrize(
    ("key", "expected", "seen"),
    [("esc", False, ["char", "esc"]), ("enter", True, ["char", "enter"])],
)
def test_overlay_loop_ends_when_the_box_decides(
    key: str, expected: bool, seen: list[str]
) -> None:
    with _mock_server("router") as (url, _state):
        tui = _make_tui(url)
        box = _FakeBox()
        assert run_overlay(tui, box, _keys(("char", "x"), (key, ""))) is expected
        assert box.keys == seen
        assert tui._overlay is None


def test_overlay_loop_closes_on_eof_without_asking_the_box() -> None:
    with _mock_server("router") as (url, _state):
        tui = _make_tui(url)
        box = _FakeBox()
        assert run_overlay(tui, box, _keys(("resize", ""), ("tick", ""))) is False
        assert box.keys == []
        assert tui._overlay is None


def test_overlay_is_cleared_when_the_box_fails() -> None:
    with _mock_server("router") as (url, _state):
        tui = _make_tui(url)
        box = _FakeBox()

        def broken(kind: str, val: str) -> bool | None:
            raise RuntimeError("broken box")

        box.handle_key = broken  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            run_overlay(tui, box, _keys(("char", "x")))
        assert tui._overlay is None
        assert tui._overlay_rect is None


def test_background_redraw_draws_the_box_over_chat_and_footer() -> None:
    with _mock_server("router") as (url, _state):
        tui = _make_tui(url)
        frames: list[tuple[str, list[str]]] = []

        def next_key() -> tuple[str, str]:
            if frames:
                return ("esc", "")
            # A background thread adds output and redraws while the box is open.
            tui._append_chat("output from a thread")
            worker = threading.Thread(target=tui._draw_footer)
            worker.start()
            worker.join(timeout=5.0)
            frame = tui.out.getvalue().rsplit("\033[?2026h", 1)[1]
            frames.append((frame, list(tui._last_frame_plain)))
            return ("tick", "")

        run_overlay(tui, _FakeBox(), next_key)
        frame, plain = frames[0]
        assert HIDE_CURSOR in frame
        assert any("│ box  │" in row for row in plain)
        assert any("output from a thread" in row for row in plain)
        assert "model-a" in plain[-1]

        # Once closed, the box is gone and the cursor is back.
        tui._draw_footer()
        assert not any("│ box  │" in row for row in tui._last_frame_plain)
        assert SHOW_CURSOR in tui.out.getvalue().rsplit("\033[?2026h", 1)[1]


def test_wheel_scrolls_the_box_and_clicks_outside_it_are_ignored() -> None:
    with _mock_server("router") as (url, _state):
        tui = _make_tui(url)
        box = _FakeBox()
        result = run_overlay(
            tui,
            box,
            _keys(
                ("mouse", "<64;1;1M"),
                ("mouse", "<65;50;10M"),
                ("mouse", "<0;1;1M"),
            ),
        )
        assert result is False
        assert box.scrolled == [-3, 3]
        assert box.keys == []
        assert tui._scroll_offset == 0


def test_drag_inside_the_box_copies_only_the_box_text() -> None:
    with _mock_server("router") as (url, _state):
        copied: list[str] = []
        tui = _make_tui(url, copied)
        box = _FakeBox()
        checked: list[bool] = []

        def next_key() -> tuple[str, str]:
            if not checked:
                checked.append(True)
                row = _box_row(tui) + 1
                left = tui._last_frame_plain[row - 1].index("│")
                # Press on the box text, drag far below the box and release.
                pending.extend(
                    [
                        ("mouse", f"<0;{left + 2};{row}M"),
                        ("mouse", f"<32;{left + 30};{row + 6}M"),
                        ("mouse", f"<0;{left + 30};{row + 6}m"),
                    ]
                )
            return pending.pop(0) if pending else ("eof", "")

        pending: list[tuple[str, str]] = []
        run_overlay(tui, box, next_key)
        assert [text.rstrip() for text in copied] == ["box"]
        assert tui._scroll_offset == 0
        assert tui._select_anchor is None


def test_info_panel_keys_scroll_and_close() -> None:
    panel = InfoPanel("Props", "\n".join(f"row {i}" for i in range(50)))
    lines, _metas, cursor = panel.render(60, 12, False)
    assert cursor is None
    assert len(lines) == 12

    def press(kind: str, val: str = "") -> int:
        assert panel.handle_key(kind, val) is None
        panel.render(60, 12, False)
        return panel.offset

    # Ten rows show, so a page is nine rows.
    assert press("down") == 1
    assert press("page_down") == 10
    assert press("end") == 40
    assert press("down") == 40
    assert press("page_up") == 31
    assert press("home") == 0
    assert press("up") == 0
    panel.scroll(3)
    assert panel.offset == 3
    assert press("char", "x") == 3

    for kind, val in (("esc", ""), ("enter", ""), ("char", "q")):
        assert panel.handle_key(kind, val) is False


def test_show_panel_copies_its_text_and_leaves_the_chat_alone() -> None:
    with _mock_server("router") as (url, _state):
        copied: list[str] = []
        tui = _make_tui(url, copied)
        entries_before = len(tui._chat_entries)
        body = "\033[36mmodel\033[0m: model-a\nctx: 32768"
        seen: list[list[str]] = []

        def next_key() -> tuple[str, str]:
            seen.append(list(tui._last_frame_plain))
            if len(seen) == 1:
                assert PANEL_BLOCK_ID in tui._code_contents
                row = next(i for i, r in enumerate(seen[0]) if "[ Copy ]" in r)
                col = seen[0][row].index("[ Copy ]")
                return ("mouse", f"<0;{col + 1};{row + 1}M")
            return ("esc", "")

        show_panel(tui, "Config", body, next_key)
        assert any("model: model-a" in row for row in seen[0])
        assert any("[ Copied! ]" in row for row in seen[1])
        assert copied == ["model: model-a\nctx: 32768"]
        assert PANEL_BLOCK_ID not in tui._code_contents
        assert len(tui._chat_entries) == entries_before
        assert tui._overlay is None
