"""Tests for the full-screen ANSI compositor."""

from __future__ import annotations

from potagent.providers.types import ModelInfo
from potagent.ui.ansi import (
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
from potagent.ui.screen import render_full_screen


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
