"""Tests for model, tree, and session modal pickers."""

from __future__ import annotations

import time

from potagent.providers.types import ModelInfo
from potagent.sessions import SessionSummary
from potagent.tree import ConversationTree
from potagent.tui.completions import get_completions
from potagent.ui.ansi import (
    display_width,
)
from potagent.ui.pickers import (
    ModelPickerState,
    SessionPickerState,
    TreePickerState,
    render_model_picker,
    render_session_picker,
    render_tree_picker,
)


def test_model_picker_state_sorting_filtering_navigation_and_server_label() -> None:
    models = [
        ModelInfo(id="z-unloaded", status="unloaded"),
        ModelInfo(id="a-loaded", status="loaded", n_ctx=32768),
        ModelInfo(id="gemma-3-4b", status="sleeping"),
    ]
    picker = ModelPickerState(
        models,
        active_model="a-loaded",
        server_label="llama-server (router)",
    )
    assert [m.id for m in picker.filtered()] == ["a-loaded", "gemma-3-4b", "z-unloaded"]
    assert picker.selected_id() == "a-loaded"

    lines, _, _ = render_model_picker(picker, width=80, use_color=False)
    rendered = "\n".join(lines)
    assert "❱ ✓ a-loaded" in rendered
    assert "llama-server (router) [current · loaded | ctx 32,768]" in rendered
    assert "llama-server (router) [sleeping]" in rendered
    assert "llama-server (router) [unloaded]" in rendered
    for line in lines:
        assert display_width(line) <= 80

    picker.move(1)
    assert picker.selected_id() == "gemma-3-4b"
    picker.set_query("z-un")
    assert picker.selected_id() == "z-unloaded"


def test_tree_picker_render_and_completions() -> None:
    tree = ConversationTree()
    tree.record_turn(
        user_text="First prompt",
        assistant_summary="First reply",
        messages=[
            {"role": "user", "content": "First prompt"},
            {"role": "assistant", "content": "First reply"},
        ],
        chat_entries=[],
        next_entry_id=3,
        total_tokens=42,
        tool_count=2,
    )
    tree.record_turn(
        user_text="Second prompt",
        assistant_summary="Second reply",
        messages=[],
        chat_entries=[],
        next_entry_id=5,
        total_tokens=90,
    )
    tree.navigate(2)
    tree.record_turn(
        user_text="Branch prompt",
        assistant_summary="Branch reply",
        messages=[],
        chat_entries=[],
        next_entry_id=7,
    )

    state = TreePickerState(tree.flatten())
    assert state.selected_id() == 6

    lines, c_row, _c_col = render_tree_picker(state, width=72, use_color=False)
    assert c_row == 1
    assert "Conversation Tree" in lines[0]
    joined = "\n".join(lines)
    assert "* " in joined
    assert "[current]" in joined
    assert "2 tools" in joined
    assert "├─" in joined or "└─" in joined
    for line in lines:
        assert display_width(line) <= 72

    state.set_query("Second")
    assert [r.node.id for r in state.filtered()] == [3, 4]
    state.move(1)
    assert state.selected_id() == 4

    comps = get_completions(
        "/tree #2",
        models=[ModelInfo(id="model-a")],
        router_mode=True,
        tree=tree,
    )
    assert [c.insert_text for c in comps] == ["/tree 2"]


def test_session_picker_render_and_completions(tmp_path: object) -> None:
    from pathlib import Path

    now = time.time()
    p1 = Path(str(tmp_path)) / "1111aaaa-0000-0000-0000-000000000001.jsonl"
    p2 = Path(str(tmp_path)) / "2222bbbb-0000-0000-0000-000000000002.jsonl"
    s1 = SessionSummary(
        id="1111aaaa-0000-0000-0000-000000000001",
        path=p1,
        workspace="/home/u/repo",
        created_at=now - 120,
        updated_at=now - 30,
        turn_count=3,
        branch_count=2,
        model="Qwen4-35B-A3B",
    )
    s2 = SessionSummary(
        id="2222bbbb-0000-0000-0000-000000000002",
        path=p2,
        workspace="/home/u/other",
        created_at=now - 3600,
        updated_at=now - 3000,
        turn_count=1,
        branch_count=1,
        model="gemma-3-4b",
    )

    state = SessionPickerState([s1, s2], active_session_id=s1.id, all_workspaces=True)
    assert state.selected_session() == s1
    lines, c_row, _c_col = render_session_picker(state, width=76, use_color=False)
    assert c_row == 1
    assert "Resume Session (all workspaces)" in lines[0]
    joined = "\n".join(lines)
    assert "* " in joined
    assert "1111aaaa" in joined
    assert "2 branches" in joined
    for line in lines:
        assert display_width(line) <= 76

    state.set_query("gemma")
    assert [s.id for s in state.filtered()] == [s2.id]

    comps = get_completions(
        "/resume qwen",
        models=[ModelInfo(id="model-a")],
        router_mode=True,
        sessions=[s1, s2],
    )
    assert [c.insert_text for c in comps] == ["/resume 1111aaaa"]


def test_session_picker_rows_fit_with_wide_model_names() -> None:
    now = time.time()
    from pathlib import Path

    sessions = [
        SessionSummary(
            id="0123456789abcdef",
            path=Path("/tmp/s.jsonl"),
            workspace="/tmp/作業ディレクトリ",
            created_at=now,
            updated_at=now,
            turn_count=3,
            branch_count=2,
            model="日本語のモデル名前です",
        )
    ]
    for all_ws in (False, True):
        state = SessionPickerState(sessions, all_workspaces=all_ws)
        for width in (48, 60, 100):
            lines, _row, _col = render_session_picker(
                state, width=width, use_color=False
            )
            assert all(display_width(ln) <= width for ln in lines)
