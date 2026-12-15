"""Tests for boxed scrollable UI panels (code, tool, context)."""

from __future__ import annotations

from potagent.ui.ansi import (
    display_width,
    strip_ansi,
)
from potagent.ui.panels import (
    INFO_PANEL_HINT,
    INFO_PANEL_MIN_WIDTH,
    render_code_block,
    render_context_panel,
    render_info_panel,
    render_tool_block,
)


def test_render_code_block_scrolling_and_copy_button() -> None:
    code = "\n".join(f"line_{i} = {i}" for i in range(25))
    lines, metas, offset, max_scroll = render_code_block(
        code,
        lang="python",
        width=60,
        scroll_offset=2,
        max_height=10,
        copied=False,
        use_color=True,
        block_id="e1:c0",
    )
    assert offset == 2
    assert max_scroll == 15
    assert len(lines) == 12  # top + 10 visible code rows + bottom
    assert "3-12/25" in strip_ansi(lines[0])
    assert "[ Copy ]" in strip_ansi(lines[-1])
    assert metas[1].min_col == 4
    assert metas[1].max_col == 57
    assert metas[-1].copy_span is not None
    lo, hi = metas[-1].copy_span
    assert strip_ansi(lines[-1])[lo : hi + 1] == "[ Copy ]"
    for ln in lines:
        assert display_width(ln) <= 60

    c_lines, _, _, _ = render_code_block(
        code,
        lang="python",
        width=60,
        scroll_offset=0,
        max_height=10,
        copied=True,
        use_color=False,
        block_id="e1:c0",
    )
    assert "[ Copied! ]" in c_lines[-1]


def test_render_code_block_tabs_keep_right_border_aligned() -> None:
    makefile = "all:\n\t@echo hello\n\t\techo nested"
    lines, _, _, _ = render_code_block(
        makefile,
        lang="makefile",
        width=40,
        use_color=False,
        block_id="m1",
    )
    assert all("\t" not in ln for ln in lines)
    assert {display_width(ln) for ln in lines} == {40}
    assert any("│     @echo hello" in ln for ln in lines)
    assert any("│         echo nested" in ln for ln in lines)


def test_render_tool_block_full_args_output_scroll_and_copy() -> None:
    out_text = "\n".join(f"row_{i:02d}" for i in range(25))
    lines, metas, offset, max_scroll, copy_text = render_tool_block(
        name="write_file",
        arguments_raw='{"path": "a.py", "content": "x = 1\\ny = 2"}',
        output=out_text,
        status="ok",
        elapsed=1.2,
        width=60,
        scroll_offset=0,
        max_height=10,
        use_color=False,
        block_id="t1",
        follow_tail=True,
    )
    assert offset == max_scroll > 0
    assert "write_file (1.2s)" in lines[0]
    assert "✓" in lines[0]
    assert "▾" in lines[0]
    assert metas[0].tool_toggle_span is not None
    assert "[ Copy ]" in lines[-1]
    assert metas[-1].copy_span is not None
    assert any("row_24" in ln for ln in lines)
    assert "path: a.py" in copy_text
    assert "x = 1" in copy_text
    assert "row_00" in copy_text and "row_24" in copy_text

    compact, c_metas, c_off, c_max, _ = render_tool_block(
        name="write_file",
        arguments_raw='{"path": "a.py", "content": "x = 1\\ny = 2"}',
        output=out_text,
        status="ok",
        elapsed=1.2,
        width=60,
        use_color=False,
        block_id="t1",
        collapsed=True,
    )
    assert len(compact) == 1
    assert c_off == 0 and c_max == 0
    assert "▸ ✓ write_file" in compact[0]
    assert "25 lines" in compact[0]
    assert c_metas[0].tool_toggle_span is not None

    err_lines, _, _, _, _ = render_tool_block(
        name="run_shell",
        arguments_raw='{"command": "false"}',
        output="exit_code: 1\nstderr:\nboom",
        status="error",
        elapsed=0.3,
        width=60,
        copied=True,
        use_color=False,
        block_id="t2",
    )
    assert "✗" in err_lines[0]
    assert "error · 0.3s" in err_lines[0]
    assert "[ Copied! ]" in err_lines[-1]
    assert any("boom" in ln for ln in err_lines)


def test_render_context_panel_expand_collapse_scroll_and_copy() -> None:
    body = "\n".join(
        [
            "Context: 200 / 16,384 est. tokens (1%) • 3 messages",
            "── Compacted Summary ──",
            "## Goal & Constraints",
            *[f"detail line {i:02d}" for i in range(25)],
            "Tip: /context <#> for a message",
        ]
    )
    lines, metas, offset, max_scroll, copy_text = render_context_panel(
        title="Compacted context (3 msgs)",
        body=body,
        width=72,
        scroll_offset=2,
        max_height=10,
        copied=False,
        use_color=False,
        block_id="x1",
        collapsed=False,
    )
    assert offset == 2
    assert max_scroll > 0
    assert len(lines) == 12
    assert "▾ ◇ Compacted context (3 msgs)" in lines[0]
    assert "3-12/" in lines[0]
    assert "[ Copy ]" in lines[-1]
    assert metas[0].tool_toggle_span is not None
    assert metas[-1].copy_span is not None
    assert copy_text == body
    for ln in lines:
        assert display_width(ln) <= 72

    copied_lines, _, _, _, _ = render_context_panel(
        title="Compacted context (3 msgs)",
        body=body,
        width=72,
        max_height=10,
        copied=True,
        use_color=False,
        block_id="x1",
        collapsed=False,
    )
    assert "[ Copied! ]" in copied_lines[-1]

    compact_lines, c_metas, c_off, c_max, c_copy = render_context_panel(
        title="Auto-compacted context",
        body=body,
        width=72,
        use_color=False,
        block_id="x2",
        collapsed=True,
    )
    assert len(compact_lines) == 1
    assert c_off == 0 and c_max == 0
    assert "▸ ◇ Auto-compacted context" in compact_lines[0]
    assert "click to expand" in compact_lines[0]
    assert c_metas[0].tool_toggle_span is not None
    assert c_copy == body
    assert display_width(compact_lines[0]) <= 72


def test_panel_rows_keep_box_width_for_awkward_content() -> None:
    # Context panel: a truncated title must not push the header past the box.
    for width in (29, 40, 68):
        for body in ("x", "\n".join(str(i) for i in range(60))):
            lines, *_ = render_context_panel(
                title="T" * 80, body=body, width=width, use_color=False
            )
            assert len({display_width(ln) for ln in lines}) == 1

    # Code block: wide-character language tags are measured in cells.
    for code in ("x", "\n".join(str(i) for i in range(40))):
        lines, *_ = render_code_block(
            code, lang="日本語のコード", width=30, use_color=False
        )
        assert len({display_width(ln) for ln in lines}) == 1

    # Code block: carriage returns never reach a rendered row.
    lines, *_ = render_code_block(
        "line1\r\nline2\rline3", lang="py", width=30, use_color=False
    )
    assert all("\r" not in ln for ln in lines)
    assert [ln.split("│")[1].strip() for ln in lines[1:-1]] == [
        "line1",
        "line2",
        "line3",
    ]

    # Tool arguments with a bare carriage return are split into rows too.
    lines, *_ = render_tool_block(
        name="x", arguments_raw='{"k": "a\\rb"}', width=40, use_color=False
    )
    assert all("\r" not in ln for ln in lines)


def test_collapsed_tool_block_skips_building_body(monkeypatch: object) -> None:
    import potagent.ui.panels as panels_mod

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("_build_tool_body must not run when collapsed=True")

    monkeypatch.setattr(panels_mod, "_build_tool_body", _boom)  # type: ignore[attr-defined]
    lines, metas, offset, max_scroll, copy_txt = render_tool_block(
        name="run_shell",
        arguments_raw='{"command": "echo hi"}',
        output="a\nb\nc",
        status="ok",
        elapsed=0.2,
        width=60,
        use_color=False,
        block_id="t99",
        collapsed=True,
    )
    assert len(lines) == 1
    assert "3 lines" in lines[0]
    assert offset == 0 and max_scroll == 0
    assert copy_txt == ""
    assert metas[0].tool_toggle_span is not None


def test_info_panel_fits_a_short_body() -> None:
    lines, metas, offset, max_scroll = render_info_panel(
        "Config", "model: a\nctx: 4096", width=96, height=20, use_color=False
    )
    assert (offset, max_scroll) == (0, 0)
    assert lines[0].startswith("╭─ Config ─")
    assert lines[1] == f"│ {'model: a':<{INFO_PANEL_MIN_WIDTH - 4}} │"
    assert INFO_PANEL_HINT in lines[-1]
    # As narrow as the bottom border allows, and as tall as the text.
    assert len(lines) == 4
    assert all(display_width(line) == INFO_PANEL_MIN_WIDTH for line in lines)

    # Only the text can be selected; the copy button sits on the bottom border.
    assert (metas[0].min_col, metas[0].max_col) == (1, 0)
    assert (metas[1].min_col, metas[1].max_col) == (2, INFO_PANEL_MIN_WIDTH - 3)
    assert (metas[-1].min_col, metas[-1].max_col) == (1, 0)
    assert metas[-1].copy_span is not None
    lo, hi = metas[-1].copy_span
    assert lines[-1][lo : hi + 1] == "[ Copy ]"


def test_info_panel_wraps_and_scrolls_a_long_body() -> None:
    body = "\n".join(f"row {i}" for i in range(50)) + "\n" + "word " * 20
    lines, _metas, offset, max_scroll = render_info_panel(
        "Props", body, width=60, height=12, scroll_offset=999, use_color=True
    )
    assert len(lines) == 12
    assert all(display_width(line) == 60 for line in lines)
    # The long line wrapped to two rows, so there are 52 rows of text.
    assert max_scroll == 42
    assert offset == 42
    assert "43-52/52" in strip_ansi(lines[0])
    assert strip_ansi(lines[-2]).startswith("│ word")


def test_info_panel_drops_the_hint_when_narrow() -> None:
    lines, metas, _, _ = render_info_panel(
        "Tools", "x", width=30, height=10, copied=True, use_color=False
    )
    assert all(display_width(line) == 30 for line in lines)
    assert "Esc" not in lines[-1]
    assert metas[-1].copy_span is not None
    lo, hi = metas[-1].copy_span
    assert lines[-1][lo : hi + 1] == "[ Copied! ]"
