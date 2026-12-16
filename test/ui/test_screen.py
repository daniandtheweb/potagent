"""Tests for the full-screen ANSI compositor."""

from __future__ import annotations

from potagent.providers.types import ModelInfo
from potagent.ui.ansi import (
    CYAN,
    RESET,
    REV_OFF,
    REV_ON,
    display_width,
    strip_ansi,
    wrap_ansi_lines,
)
from potagent.ui.footer import StatusBar, render_prompt_box, render_status_bar
from potagent.ui.pickers import (
    ModelPickerState,
    render_model_picker,
)
from potagent.ui.prompt import PromptBuffer
from potagent.ui.screen import (
    HIDE_CURSOR,
    SHOW_CURSOR,
    Overlay,
    place_overlay,
    render_full_screen,
)
from potagent.ui.selection import RowMeta, Selection


def test_full_screen_preserves_right_border_and_anchors_bottom() -> None:
    wrapped = wrap_ansi_lines(["\033[36mhello world\033[0m"], width=6)
    assert wrapped == ["\033[36mhello\033[0m", "\033[36mworld\033[0m"]

    buf = PromptBuffer()
    buf.insert("explain kv cache")
    box, b_row, b_col = render_prompt_box(buf, width=60, use_color=True)
    status = StatusBar(model_section="model-a [router]", n_ctx=32768)
    bottom = [*box, *render_status_bar(status, width=60, use_color=True)]
    assert len(bottom) == 5
    for line in bottom:
        assert display_width(line) <= 60

    chat = [f"line {i}" for i in range(15)]
    frame, offset, plain, frame_meta = render_full_screen(
        chat,
        bottom,
        bottom_cursor_row=b_row,
        bottom_cursor_col=b_col,
        cols=60,
        rows=10,
        scroll_offset=0,
    )
    assert offset == 0
    assert len(plain) == 10
    assert len(frame_meta) == 10
    assert not frame.endswith("\n")

    body = frame.split("\033[H", 1)[1].rsplit("\033[", 1)[0]
    rendered_rows = body.split("\n")
    assert len(rendered_rows) == 10
    assert strip_ansi(rendered_rows[0]) == "line 10"
    assert strip_ansi(rendered_rows[4]) == "line 14"
    assert rendered_rows[5].endswith("╮\033[0m")
    assert "\033[K" not in rendered_rows[5]
    assert rendered_rows[7].endswith("╯\033[0m")
    assert "\033[K" not in rendered_rows[7]
    assert "ctx" in strip_ansi(rendered_rows[8])
    assert "model-a" in strip_ansi(rendered_rows[9])

    scrolled, s_offset, _, _ = render_full_screen(
        chat,
        bottom,
        bottom_cursor_row=b_row,
        bottom_cursor_col=b_col,
        cols=60,
        rows=10,
        scroll_offset=99,
    )
    assert s_offset == 10
    s_body = scrolled.split("\033[H", 1)[1].rsplit("\033[", 1)[0]
    assert strip_ansi(s_body.split("\n")[0]) == "line 0"

    picker = ModelPickerState(
        [
            ModelInfo(id="model-a", status="loaded", n_ctx=32768),
            ModelInfo(id="ggml-org/gemma-3-4b-it-GGUF:Q4_K_M", status="unloaded"),
        ],
        active_model="model-a",
    )
    p_lines, p_row, p_col = render_model_picker(picker, width=60, use_color=True)
    assert "Select Model" in strip_ansi(p_lines[0])
    assert p_row == 1
    assert p_col >= 11
    for line in p_lines:
        assert display_width(line) <= 60


def _frame_rows(frame: str) -> list[str]:
    """The drawn rows of a frame, without the escape codes around them."""
    body = frame.split("\033[H", 1)[1].split("\033[?25", 1)[0]
    return [row.removesuffix("\033[K") for row in body.split("\n")]


def _render_with_overlay(
    overlay: Overlay | None, selection: Selection | None = None
) -> tuple[str, list[str], list[RowMeta]]:
    chat = [f"{CYAN}{'chat row ' + str(i):<30}{RESET}" for i in range(8)]
    frame, _, plain, meta = render_full_screen(
        chat,
        ["prompt", "status"],
        bottom_cursor_row=0,
        bottom_cursor_col=3,
        cols=30,
        rows=10,
        selection=selection,
        chat_meta=[RowMeta(min_col=2) for _ in chat],
        overlay=overlay,
    )
    return frame, plain, meta


_BOX = Overlay(
    lines=["╭────────╮", "│ hello  │", "╰────────╯"],
    metas=[
        RowMeta(min_col=1, max_col=0),
        RowMeta(min_col=2, max_col=7, code_block_id="panel"),
        RowMeta(min_col=1, max_col=0, copy_span=(2, 7)),
    ],
    top=3,
    left=10,
)


def test_overlay_is_drawn_over_the_chat_with_chat_on_both_sides() -> None:
    plain_frame, plain_plain, plain_meta = _render_with_overlay(None)
    frame, plain, meta = _render_with_overlay(_BOX)

    rows, plain_rows = _frame_rows(frame), _frame_rows(plain_frame)
    for i in (0, 1, 2, 6, 7, 8, 9):
        assert rows[i] == plain_rows[i]
        assert plain[i] == plain_plain[i]
        assert meta[i] == plain_meta[i]

    assert plain[3] == "chat row 3╭────────╮          "
    assert plain[4] == "chat row 4│ hello  │          "
    assert plain[5] == "chat row 5╰────────╯          "
    # The chat keeps its colour on the right of the box.
    assert rows[4].endswith(f"{RESET}{CYAN}          {RESET}")
    assert [strip_ansi(row) for row in rows] == plain


def test_overlay_metas_move_to_screen_columns() -> None:
    _, _, meta = _render_with_overlay(_BOX)
    assert meta[4] == RowMeta(min_col=12, max_col=17, code_block_id="panel")
    assert meta[5].copy_span == (12, 17)


def test_selection_over_an_overlay_stays_inside_the_box() -> None:
    frame, _, _ = _render_with_overlay(_BOX, Selection(4, 0, 4, 29))
    row = _frame_rows(frame)[4]
    assert REV_ON in row
    selected = row.split(REV_ON, 1)[1].split(REV_OFF, 1)[0]
    assert strip_ansi(selected) == "hello "


def test_overlay_never_covers_the_footer() -> None:
    tall = Overlay(
        lines=[f"box {i}" for i in range(6)],
        metas=[RowMeta() for _ in range(6)],
        top=5,
        left=0,
    )
    _, plain, _ = _render_with_overlay(tall)
    assert [row[:5] for row in plain[5:8]] == ["box 0", "box 1", "box 2"]
    assert plain[8:] == ["prompt", "status"]


def test_overlay_cursor_moves_or_hides_the_cursor() -> None:
    frame, _, _ = _render_with_overlay(None)
    assert frame.endswith(f"{SHOW_CURSOR}\033[9;3H\033[?2026l")

    frame, _, _ = _render_with_overlay(_BOX)
    assert frame.endswith(f"{HIDE_CURSOR}\033[9;3H\033[?2026l")

    with_field = Overlay(_BOX.lines, _BOX.metas, top=3, left=10, cursor=(1, 4))
    frame, _, _ = _render_with_overlay(with_field)
    assert frame.endswith(f"{SHOW_CURSOR}\033[5;14H\033[?2026l")


def test_place_overlay_centres_the_box_in_the_chat_area() -> None:
    assert place_overlay(4, 20, cols=80, chat_height=20) == (8, 30)
    # Odd space leaves the extra row or column below and on the right.
    assert place_overlay(3, 21, cols=80, chat_height=20) == (8, 29)
    # A box bigger than the space starts at the top left corner.
    assert place_overlay(30, 100, cols=80, chat_height=20) == (0, 0)
    assert place_overlay(4, 20, cols=80, chat_height=0) == (0, 30)


def test_full_screen_preserves_and_slices_bottom_meta() -> None:
    top_meta = RowMeta(todo_toggle_span=(0, 39))
    bottom_lines = ["todo_top", "todo_body", "todo_bot", "prompt", "status"]
    bottom_meta = [top_meta, RowMeta(), RowMeta(), RowMeta(), RowMeta()]

    _frame, _offset, _plain, frame_meta = render_full_screen(
        ["chat 0", "chat 1"],
        bottom_lines,
        bottom_cursor_row=3,
        bottom_cursor_col=1,
        cols=40,
        rows=8,
        bottom_meta=bottom_meta,
    )
    assert len(frame_meta) == 8
    assert frame_meta[3] == top_meta
    assert all(m == RowMeta() for m in frame_meta[4:])

    # When bottom_lines exceeds screen rows, bottom_meta slices from the tail too.
    prompt_meta = RowMeta(todo_toggle_span=(1, 10))
    _frame, _offset, _plain, clipped_meta = render_full_screen(
        [],
        bottom_lines,
        bottom_cursor_row=3,
        bottom_cursor_col=1,
        cols=40,
        rows=2,
        bottom_meta=[top_meta, RowMeta(), RowMeta(), prompt_meta, RowMeta()],
    )
    assert clipped_meta == [prompt_meta, RowMeta()]
