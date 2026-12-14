"""Tests for potagent.tree conversation tree snapshots and branching."""

from __future__ import annotations

import pytest

from potagent.tree import ConversationTree, summarize_text


def test_summarize_text_handles_multiline_and_blank() -> None:
    assert summarize_text("\n   hello   world \n second line") == "hello world"
    assert summarize_text("   \n  \t ") == "(empty)"
    assert summarize_text("", fallback="(none)") == "(none)"


def test_tree_record_navigate_branch_and_snapshot_isolation() -> None:
    sys_msgs = [{"role": "system", "content": "be helpful"}]
    tree = ConversationTree(system_messages=sys_msgs)
    assert tree.current_id == 0
    assert tree.has_history() is False
    assert tree.branch_count() == 1

    # Mutating caller list does not affect root snapshot.
    sys_msgs.append({"role": "user", "content": "mutated"})
    assert len(tree.nodes[0].messages) == 1

    msgs1 = [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "First prompt"},
        {"role": "assistant", "content": "First reply"},
    ]
    u1, a1 = tree.record_turn(
        user_text="First prompt",
        assistant_summary="First reply",
        messages=msgs1,
        chat_entries=[],
        next_entry_id=3,
        total_tokens=100,
        model="qwen",
        tool_count=1,
    )
    assert (u1.id, a1.id) == (1, 2)
    assert tree.current_id == 2
    assert tree.has_history() is True

    # Mutating msgs1 after recording does not alter a1 snapshot.
    msgs1.append({"role": "user", "content": "stray"})
    assert len(a1.messages) == 3

    msgs2 = [
        *tree.nodes[2].messages,
        {"role": "user", "content": "Second prompt"},
        {"role": "assistant", "content": "Second reply"},
    ]
    u2, a2 = tree.record_turn(
        user_text="Second prompt",
        assistant_summary="Second reply",
        messages=msgs2,
        chat_entries=[],
        next_entry_id=5,
        total_tokens=220,
        model="qwen",
    )
    assert (u2.id, a2.id) == (3, 4)
    assert tree.current_id == 4
    assert tree.branch_count() == 1

    # Rewind to assistant #2 and create sibling branch #5 -> #6.
    dest, prefill = tree.navigate(2)
    assert dest is a1
    assert prefill is None
    assert tree.current_id == 2

    msgs3 = [
        *dest.messages,
        {"role": "user", "content": "Alt branch"},
        {"role": "assistant", "content": "Alt reply"},
    ]
    u3, a3 = tree.record_turn(
        user_text="Alt branch",
        assistant_summary="Alt reply",
        messages=msgs3,
        chat_entries=[],
        next_entry_id=7,
        total_tokens=180,
        model="qwen",
    )
    assert (u3.id, a3.id) == (5, 6)
    assert tree.branch_count() == 2
    assert tree.active_path_ids() == {0, 1, 2, 5, 6}

    # Check Unicode box connectors in flatten().
    flat = tree.flatten()
    by_id = {row.node.id: row for row in flat}
    assert by_id[0].connector == ""
    assert by_id[1].connector == "└─ "
    assert by_id[2].connector == "   └─ "
    assert by_id[3].connector == "      ├─ "
    assert by_id[4].connector == "      │  └─ "
    assert by_id[5].connector == "      └─ "
    assert by_id[6].connector == "         └─ "
    assert by_id[6].is_current is True
    assert by_id[4].on_active_path is False

    # Selecting user node #3 rewinds to its parent #2 and yields prefill text.
    dest_u, prefill_u = tree.navigate(3)
    assert dest_u is a1
    assert prefill_u == "Second prompt"
    assert tree.current_id == 2

    # Selecting root #0 rewinds to session start without losing branches.
    dest_root, prefill_root = tree.navigate(0)
    assert dest_root.kind == "root"
    assert prefill_root is None
    assert tree.branch_count() == 2

    with pytest.raises(KeyError):
        tree.navigate(999)


def test_flatten_handles_long_linear_sessions() -> None:
    tree = ConversationTree()
    for i in range(1500):
        tree.record_turn(
            user_text=f"u{i}",
            assistant_summary=f"a{i}",
            messages=[],
            chat_entries=[],
            next_entry_id=1,
        )

    rows = tree.flatten()
    assert [r.node.id for r in rows] == list(range(3001))
    assert rows[1].connector == "└─ "
    assert rows[2].connector == "   └─ "
    assert rows[-1].is_current is True
    assert all(r.on_active_path for r in rows)
