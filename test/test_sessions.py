"""Tests for potagent.sessions JSONL persistence, listing, and resumption."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from potagent.sessions import (
    SessionRecorder,
    TurnProgress,
    encode_workspace_dir,
    format_relative_time,
    list_sessions,
    load_session,
    read_session_summary,
    resolve_session_path,
)
from potagent.tree import ChatEntry, ConversationTree, TreeNode


def test_encode_workspace_dir_and_format_relative_time(tmp_path: Path) -> None:
    ws = tmp_path / "my repo" / "app"
    ws.mkdir(parents=True)
    enc = encode_workspace_dir(ws)
    assert "/" not in enc
    assert " " not in enc
    assert len(enc) <= 91
    assert enc == encode_workspace_dir(ws)
    slug, _sep, digest = enc.rpartition("-")
    assert slug.endswith("my-repo-app")
    assert len(digest) == 10 and all(c in "0123456789abcdef" for c in digest)
    assert not encode_workspace_dir(tmp_path / ("x" * 90) / ".git").startswith(".")
    assert format_relative_time(1000.0, now=1020.0) == "just now"
    assert format_relative_time(1000.0, now=1300.0) == "5m ago"
    assert format_relative_time(1000.0, now=8200.0) == "2h ago"
    assert format_relative_time(1000.0, now=1000.0 + 3 * 86400) == "3d ago"


def test_session_jsonl_roundtrip_branches_entries_head_and_title(
    tmp_path: Path,
) -> None:
    sessions_dir = tmp_path / "sessions"
    ws = tmp_path / "project"
    ws.mkdir()

    sys_msgs = [{"role": "system", "content": "sys"}]
    tree = ConversationTree(system_messages=sys_msgs)
    rec = SessionRecorder(
        sessions_dir=sessions_dir,
        workspace=ws,
        system_messages=sys_msgs,
    )
    # File is NOT created until the first recorded turn.
    assert not rec.path.exists()
    assert not list_sessions(sessions_dir, workspace=ws)

    # Turn 1 with thinking + tool entry.
    t1_msgs = [
        {"role": "user", "content": "Inspect alpha"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "read_file",
            "content": "ok",
        },
        {"role": "assistant", "content": "Done inspecting."},
    ]
    t1_entries = [
        ChatEntry(kind="user", text="Inspect alpha"),
        ChatEntry(kind="thinking", text="checking", entry_id=1, collapsed=True),
        ChatEntry(
            kind="tool",
            text="",
            entry_id=2,
            collapsed=True,
            tool_name="read_file",
            tool_args='{"path":"a.txt"}',
            tool_output="ok",
            tool_status="ok",
            tool_elapsed=0.25,
        ),
        ChatEntry(kind="assistant", text="Done inspecting.", entry_id=3),
    ]
    u1, a1 = tree.record_turn(
        user_text="Inspect alpha",
        assistant_summary="Done inspecting.",
        messages=[*sys_msgs, *t1_msgs],
        chat_entries=t1_entries,
        next_entry_id=4,
        total_tokens=150,
        model="Qwen4-35B-A3B",
        tool_count=1,
    )
    rec.append_turn(u1, a1, messages_delta=t1_msgs, chat_entries_delta=t1_entries)
    assert rec.path.is_file()
    assert rec.saved is True

    # Turn 2 on main branch.
    t2_msgs = [
        {"role": "user", "content": "Second prompt"},
        {"role": "assistant", "content": "Second reply"},
    ]
    t2_entries = [
        ChatEntry(kind="user", text="Second prompt"),
        ChatEntry(kind="assistant", text="Second reply", entry_id=4),
    ]
    u2, a2 = tree.record_turn(
        user_text="Second prompt",
        assistant_summary="Second reply",
        messages=[*a1.messages, *t2_msgs],
        chat_entries=[*a1.chat_entries, *t2_entries],
        next_entry_id=5,
        total_tokens=220,
        model="Qwen4-35B-A3B",
    )
    rec.append_turn(u2, a2, messages_delta=t2_msgs, chat_entries_delta=t2_entries)

    # Branch back to a1 (#2), record alt turn (#5 -> #6), then jump head.
    tree.navigate(a1.id)
    t3_msgs = [
        {"role": "user", "content": "Alt branch"},
        {"role": "assistant", "content": "Alt reply"},
    ]
    t3_entries = [
        ChatEntry(kind="user", text="Alt branch"),
        ChatEntry(kind="assistant", text="Alt reply", entry_id=4),
    ]
    u3, a3 = tree.record_turn(
        user_text="Alt branch",
        assistant_summary="Alt reply",
        messages=[*a1.messages, *t3_msgs],
        chat_entries=[*a1.chat_entries, *t3_entries],
        next_entry_id=5,
        total_tokens=195,
        model="Qwen4-35B-A3B",
    )
    rec.append_turn(u3, a3, messages_delta=t3_msgs, chat_entries_delta=t3_entries)
    tree.navigate(a1.id)
    rec.append_head(a1.id)

    # Append a truncated trailing line to verify crash resilience.
    with rec.path.open("a", encoding="utf-8") as fh:
        fh.write('{"type": "node", "broken": ')

    summary = read_session_summary(rec.path)
    assert summary is not None
    assert summary.id == rec.session_id
    assert summary.turn_count == 3
    assert summary.branch_count == 2
    assert summary.current_id == a1.id
    assert summary.total_tokens == 150

    banner = [ChatEntry(kind="normal", text="Banner")]
    loaded = load_session(rec.path, root_entries=banner, root_next_entry_id=1)
    assert loaded.tree.current_id == a1.id
    assert loaded.tree.branch_count() == 2
    assert [e.text for e in loaded.tree.nodes[a1.id].chat_entries] == [
        "Banner",
        "Inspect alpha",
        "checking",
        "",
        "Done inspecting.",
    ]
    tool_entry = loaded.tree.nodes[a1.id].chat_entries[3]
    assert tool_entry.kind == "tool"
    assert tool_entry.tool_name == "read_file"
    assert tool_entry.collapsed is True
    assert tool_entry.tool_elapsed == pytest.approx(0.25)
    # Alt branch (#6) still holds full branched messages.
    alt_msgs = [
        m["content"] for m in loaded.tree.nodes[a3.id].messages if m.get("content")
    ]
    assert alt_msgs == [
        "sys",
        "Inspect alpha",
        "ok",
        "Done inspecting.",
        "Alt branch",
        "Alt reply",
    ]


def test_list_and_resolve_session_prefix_and_ambiguity(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()

    def _write(ws: Path, sid: str, prompt: str, ts: float) -> Path:
        p = sessions_dir / encode_workspace_dir(ws) / f"{sid}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(
                {
                    "type": "session",
                    "version": 1,
                    "id": sid,
                    "workspace": str(ws.resolve()),
                    "created_at": ts,
                }
            ),
            json.dumps(
                {
                    "type": "node",
                    "id": 1,
                    "parent_id": 0,
                    "kind": "user",
                    "user_text": prompt,
                    "created_at": ts,
                }
            ),
            json.dumps(
                {
                    "type": "node",
                    "id": 2,
                    "parent_id": 1,
                    "kind": "assistant",
                    "summary": "ok",
                    "messages_delta": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": "ok"},
                    ],
                    "chat_entries_delta": [],
                    "next_entry_id": 1,
                    "created_at": ts,
                }
            ),
        ]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    now = time.time()
    p1 = _write(ws1, "aaa11111-0000-0000-0000-000000000001", "Older WS1", now - 600)
    p2 = _write(ws1, "aaa22222-0000-0000-0000-000000000002", "Newer WS1", now - 60)
    p3 = _write(ws2, "bbb33333-0000-0000-0000-000000000003", "Other WS2", now - 10)

    ws1_list = list_sessions(sessions_dir, workspace=ws1)
    assert [s.path.resolve() for s in ws1_list] == [p2.resolve(), p1.resolve()]

    all_list = list_sessions(sessions_dir, workspace=ws1, all_workspaces=True)
    assert [s.path.resolve() for s in all_list] == [
        p3.resolve(),
        p2.resolve(),
        p1.resolve(),
    ]

    assert resolve_session_path(sessions_dir, "aaa2", workspace=ws1) == p2.resolve()
    assert resolve_session_path(sessions_dir, "bbb3", workspace=ws1) == p3.resolve()
    assert resolve_session_path(sessions_dir, str(p1), workspace=ws2) == p1.resolve()

    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_session_path(sessions_dir, "aaa", workspace=ws1)
    with pytest.raises(FileNotFoundError):
        resolve_session_path(sessions_dir, "missing", workspace=ws1)


def test_session_compaction_and_snapshot_round_trip(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    sessions_dir = tmp_path / "sessions"
    sys_msgs = [{"role": "system", "content": "sys"}]
    tree = ConversationTree(system_messages=sys_msgs)
    rec = SessionRecorder(
        sessions_dir=sessions_dir,
        workspace=ws,
        system_messages=sys_msgs,
    )

    msgs1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
    ]
    e1 = [
        ChatEntry(kind="user", text="Turn 1"),
        ChatEntry(kind="assistant", text="Reply 1", entry_id=1),
    ]
    u1, a1 = tree.record_turn(
        user_text="Turn 1",
        assistant_summary="Reply 1",
        messages=msgs1,
        chat_entries=e1,
        next_entry_id=2,
        total_tokens=200,
        model="m1",
    )
    rec.append_turn(u1, a1, messages_delta=msgs1[1:], chat_entries_delta=e1)

    comp_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "[Conversation Summary]\nSummary text"},
        {"role": "assistant", "content": "Understood."},
    ]
    comp_entry = ChatEntry(kind="normal", text="[compacted: 200 -> 40 est. tokens]")
    c_node = tree.record_compaction(
        summary="Summary text",
        messages=comp_msgs,
        chat_entries=[*e1, comp_entry],
        next_entry_id=2,
        total_tokens=40,
        model="m1",
    )
    rec.append_compaction(c_node, chat_entries_delta=[comp_entry])

    snap_msgs = [
        *comp_msgs,
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "content": "Reply 2"},
    ]
    e2 = [
        ChatEntry(kind="user", text="Turn 2"),
        ChatEntry(kind="assistant", text="Reply 2", entry_id=2),
    ]
    u2, a2 = tree.record_turn(
        user_text="Turn 2",
        assistant_summary="Reply 2",
        messages=snap_msgs,
        chat_entries=[*e1, comp_entry, *e2],
        next_entry_id=3,
        total_tokens=120,
        model="m1",
    )
    rec.append_turn(
        u2,
        a2,
        messages_delta=snap_msgs[-2:],
        chat_entries_delta=e2,
        messages_snapshot=snap_msgs,
    )

    summary = read_session_summary(rec.path)
    assert summary is not None
    assert summary.turn_count == 2
    assert summary.total_tokens == 120

    loaded = load_session(rec.path)
    comp_loaded = loaded.tree.get(c_node.id)
    assert comp_loaded is not None
    assert comp_loaded.kind == "compaction"
    assert comp_loaded.messages == comp_msgs

    cur_loaded = loaded.tree.get(loaded.tree.current_id)
    assert cur_loaded is not None
    assert cur_loaded.messages == snap_msgs


def test_load_session_advances_head_past_earlier_head_record(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    sessions_dir = tmp_path / "sessions"
    tree = ConversationTree()
    rec = SessionRecorder(sessions_dir=sessions_dir, workspace=ws)

    m1 = [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"}]
    u1, a1 = tree.record_turn(
        user_text="Q1",
        assistant_summary="A1",
        messages=m1,
        chat_entries=[],
        next_entry_id=1,
    )
    rec.append_turn(u1, a1, messages_delta=m1, chat_entries_delta=[])

    m2 = [
        *m1,
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "A2"},
    ]
    u2, a2 = tree.record_turn(
        user_text="Q2",
        assistant_summary="A2",
        messages=m2,
        chat_entries=[],
        next_entry_id=1,
    )
    rec.append_turn(u2, a2, messages_delta=m2[-2:], chat_entries_delta=[])

    # Jump to a1 and append a head record, then continue chatting + compacting.
    tree.navigate(a1.id)
    rec.append_head(a1.id)

    m3 = [
        *m1,
        {"role": "user", "content": "Q3"},
        {"role": "assistant", "content": "A3"},
    ]
    u3, a3 = tree.record_turn(
        user_text="Q3",
        assistant_summary="A3",
        messages=m3,
        chat_entries=[],
        next_entry_id=1,
    )
    rec.append_turn(u3, a3, messages_delta=m3[-2:], chat_entries_delta=[])

    c1 = tree.record_compaction(
        summary="Compacted",
        messages=[{"role": "user", "content": "[Conversation Summary]\nCompacted"}],
        chat_entries=[],
        next_entry_id=1,
    )
    rec.append_compaction(c1, chat_entries_delta=[])

    summary = read_session_summary(rec.path)
    loaded = load_session(rec.path)
    assert summary is not None
    assert summary.current_id == c1.id
    assert loaded.tree.current_id == c1.id

    # A head record appended after c1 moves head back to a2.
    tree.navigate(a2.id)
    rec.append_head(a2.id)
    summary2 = read_session_summary(rec.path)
    loaded2 = load_session(rec.path)
    assert summary2 is not None
    assert summary2.current_id == a2.id
    assert loaded2.tree.current_id == a2.id


def test_list_sessions_separates_workspaces_with_colliding_dir_names(
    tmp_path: Path,
) -> None:
    sessions_dir = tmp_path / "sessions"
    ws_a = tmp_path / "my-app"
    ws_b = tmp_path / "my" / "app"
    ws_a.mkdir()
    ws_b.mkdir(parents=True)
    assert encode_workspace_dir(ws_a) != encode_workspace_dir(ws_b)

    ids: dict[str, str] = {}
    for name, ws in (("a", ws_a), ("b", ws_b)):
        tree = ConversationTree()
        rec = SessionRecorder(sessions_dir=sessions_dir, workspace=ws)
        user_node, assistant_node = tree.record_turn(
            user_text=f"hello from {name}",
            assistant_summary="hi",
            messages=[{"role": "user", "content": "x"}],
            chat_entries=[],
            next_entry_id=1,
        )
        rec.append_turn(
            user_node, assistant_node, messages_delta=[], chat_entries_delta=[]
        )
        ids[name] = rec.session_id

    assert [s.id for s in list_sessions(sessions_dir, workspace=ws_a)] == [ids["a"]]
    assert [s.id for s in list_sessions(sessions_dir, workspace=ws_b)] == [ids["b"]]
    assert {s.id for s in list_sessions(sessions_dir, all_workspaces=True)} == set(
        ids.values()
    )


def _crashed_turn(
    sessions_dir: Path, ws: Path
) -> tuple[SessionRecorder, ConversationTree]:
    """A session with one finished turn and a second one left pending."""
    tree = ConversationTree()
    rec = SessionRecorder(sessions_dir=sessions_dir, workspace=ws)
    u1, a1 = tree.record_turn(
        user_text="First",
        assistant_summary="One.",
        messages=[
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "One."},
        ],
        chat_entries=[],
        next_entry_id=1,
    )
    rec.append_turn(
        u1,
        a1,
        messages_delta=[
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "One."},
        ],
        chat_entries_delta=[],
    )
    u2, reply_id = tree.begin_turn(user_text="Second")
    reply = TreeNode(
        id=reply_id,
        parent_id=u2.id,
        kind="assistant",
        summary="Half an ans",
        created_at=time.time(),
    )
    rec.save_pending(
        u2,
        reply,
        messages_delta=[
            {"role": "user", "content": "Second"},
            {"role": "assistant", "content": "Half an ans"},
        ],
        chat_entries_delta=[ChatEntry(kind="user", text="Second")],
    )
    return rec, tree


def test_pending_turn_is_recovered_and_committed_on_resume(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    ws = tmp_path / "ws"
    ws.mkdir()
    rec, _tree = _crashed_turn(sessions_dir, ws)
    assert rec.pending_path.is_file()

    # The crashed turn shows up in listings and loads as incomplete.
    [summary] = list_sessions(sessions_dir, workspace=ws)
    assert summary.turn_count == 2
    loaded = load_session(rec.path)
    cur = loaded.tree.get(loaded.tree.current_id)
    assert cur is not None
    assert cur.id == 4
    assert cur.summary == "Half an ans [incomplete]"
    assert [m["content"] for m in cur.messages] == [
        "First",
        "One.",
        "Second",
        "Half an ans",
    ]

    # Resuming moves the recovered turn into the log before the next turn.
    resumed = SessionRecorder.from_loaded(loaded, sessions_dir=sessions_dir)
    u3, a3 = loaded.tree.record_turn(
        user_text="Third",
        assistant_summary="Three.",
        messages=[*cur.messages, {"role": "user", "content": "Third"}],
        chat_entries=[],
        next_entry_id=1,
    )
    resumed.append_turn(
        u3,
        a3,
        messages_delta=[{"role": "user", "content": "Third"}],
        chat_entries_delta=[],
    )
    assert not resumed.pending_path.exists()
    again = load_session(rec.path)
    assert again.summary.turn_count == 3
    assert again.tree.nodes[5].parent_id == 4
    assert again.tree.nodes[4].summary == "Half an ans [incomplete]"


def test_pending_turn_already_in_log_is_ignored(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    ws = tmp_path / "ws"
    ws.mkdir()
    rec, tree = _crashed_turn(sessions_dir, ws)
    # A crash after the turn was appended but before its backup was removed.
    u2 = tree.nodes[3]
    a2 = tree.finish_turn(
        u2,
        4,
        assistant_summary="Full answer.",
        messages=[],
        chat_entries=[],
        next_entry_id=1,
    )
    backup = rec.pending_path.read_bytes()
    rec.append_turn(u2, a2, messages_delta=[], chat_entries_delta=[])
    rec.pending_path.write_bytes(backup)

    loaded = load_session(rec.path)
    assert loaded.pending_records == []
    assert loaded.summary.turn_count == 2
    assert loaded.tree.nodes[4].summary == "Full answer."


def test_session_records_survive_surrogates_and_cut_lines(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    ws = tmp_path / "ws"
    ws.mkdir()
    lone = chr(0xD83D)
    tree = ConversationTree()
    rec = SessionRecorder(sessions_dir=sessions_dir, workspace=ws)
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": f"bad {lone} char"},
    ]
    u1, a1 = tree.record_turn(
        user_text="hi",
        assistant_summary="bad",
        messages=msgs,
        chat_entries=[],
        next_entry_id=1,
    )
    rec.append_turn(u1, a1, messages_delta=msgs, chat_entries_delta=[])

    # A record cut short by a crash must not swallow the next one.
    with rec.path.open("ab") as fh:
        fh.write(b'{"type": "node", "id": 9')
    m2 = [{"role": "user", "content": "next"}, {"role": "assistant", "content": "ok"}]
    u2, a2 = tree.record_turn(
        user_text="next",
        assistant_summary="ok",
        messages=[*msgs, *m2],
        chat_entries=[],
        next_entry_id=1,
    )
    rec.append_turn(u2, a2, messages_delta=m2, chat_entries_delta=[])

    loaded = load_session(rec.path)
    assert loaded.summary.turn_count == 2
    assert loaded.tree.nodes[2].messages[1]["content"] == f"bad {lone} char"
    assert loaded.tree.nodes[4].parent_id == 3


def test_save_progress_backs_up_a_resumable_conversation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    tree = ConversationTree()
    rec = SessionRecorder(sessions_dir=tmp_path / "sessions", workspace=ws)
    user, reply_id = tree.begin_turn(user_text="Run both")
    calls = [
        {
            "id": c,
            "type": "function",
            "function": {"name": "run_shell", "arguments": "{}"},
        }
        for c in ("c1", "c2")
    ]
    rec.save_progress(
        TurnProgress(
            user_node=user,
            reply_id=reply_id,
            messages_delta=[
                {"role": "user", "content": "Run both"},
                {"role": "assistant", "content": "", "tool_calls": calls},
                {"role": "tool", "tool_call_id": "c1", "content": "one"},
            ],
            chat_entries_delta=[
                ChatEntry(kind="user", text="Run both"),
                ChatEntry(kind="tool", text="", entry_id=1, tool_status="running"),
            ],
            next_entry_id=2,
            tool_count=2,
        )
    )
    loaded = load_session(rec.path)
    cur = loaded.tree.nodes[reply_id]
    assert cur.summary == "(2 tool calls) [incomplete]"
    # The call still running gets a placeholder result, so the server accepts it.
    assert cur.messages[-1] == {
        "role": "tool",
        "tool_call_id": "c2",
        "name": "run_shell",
        "content": "[interrupted: no result saved]",
    }
    [tool_entry] = [e for e in cur.chat_entries if e.kind == "tool"]
    assert tool_entry.tool_status == "error"
    assert tool_entry.tool_output == "[interrupted]"
