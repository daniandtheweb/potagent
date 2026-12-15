"""Tests for TUI /tree navigation, /clear (/new), and /resume autosave flows."""

from __future__ import annotations

import io
import json

from potagent.config import Config
from potagent.providers.events import StreamDone, TextDelta, ToolCallDelta
from potagent.providers.llamacpp.client import LlamaClient
from potagent.sessions import encode_workspace_dir, list_sessions, load_session
from potagent.tools.spec import TodoItem
from potagent.tui.app import InlineTUI
from test.providers.llamacpp.test_client import _mock_server
from test.tui.helpers import keys_from_text


def test_tui_tree_navigation_branches_and_prefills_prompt(
    tmp_path: object,
) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        replies = iter(["First reply.", "Second reply.", "Alt reply."])

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            yield TextDelta(next(replies))
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]

        # Run 2 turns -> rows are #0 root, #1 u1, #2 a1, #3 u2, #4 a2 (current).
        # Step 1: /tree, up twice to #2, Enter -> rewinds to Turn 1.
        # Step 2: send "Alt branch" -> forks #5/#6 under #2.
        # Step 3: /tree #3 -> selects u2, rewinds to #2 and prefills "Second prompt".
        # Step 4: send Ctrl+U then "/tree 0" -> returns to root #0 cleanly.
        keys = iter(
            [
                *keys_from_text("First prompt"),
                ("enter", ""),
                *keys_from_text("Second prompt"),
                ("enter", ""),
                *keys_from_text("/tree"),
                ("enter", ""),
                ("up", ""),
                ("up", ""),
                ("enter", ""),
                *keys_from_text("Alt branch"),
                ("enter", ""),
                *keys_from_text("/tree #3"),
                ("enter", ""),
                ("ctrl+u", ""),
                *keys_from_text("/tree 0"),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )

        # Capture snapshots via inspecting messages/tree before /tree #3 and /tree 0.
        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )
        observed: dict[str, object] = {}
        orig_nav = tui._navigate_to_tree_node

        def _spy_nav(node_id: int) -> None:
            orig_nav(node_id)
            if node_id == 2:
                observed["after_rewind_msgs"] = [dict(m) for m in tui.messages]
            elif node_id == 3:
                observed["prefill_prompt"] = tui._prompt.text
                observed["prefill_msgs"] = [dict(m) for m in tui.messages]

        tui._navigate_to_tree_node = _spy_nav  # type: ignore[method-assign]
        tui.run()

        output = out.getvalue()
        assert "Switched to #2 (First reply.)." in output
        assert observed["after_rewind_msgs"] == [
            {"role": "user", "content": "First prompt"},
            {"role": "assistant", "content": "First reply."},
        ]
        assert observed["prefill_prompt"] == "Second prompt"
        assert observed["prefill_msgs"] == [
            {"role": "user", "content": "First prompt"},
            {"role": "assistant", "content": "First reply."},
        ]
        # Branch 2 (#3 -> #4) and Alt branch (#5 -> #6) are both preserved in tree.
        assert tui._tree.branch_count() == 2
        assert [m["content"] for m in tui._tree.nodes[6].messages] == [
            "First prompt",
            "First reply.",
            "Alt branch",
            "Alt reply.",
        ]
        assert tui.messages == []
        assert "Returned to session start (#0)." in output


def test_up_recalls_prompts_of_every_branch_but_not_commands(
    tmp_path: object,
) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            yield TextDelta("Reply.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            out=io.StringIO(),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )

        def no_key() -> tuple[str, str]:
            return ("eof", "")

        def press(kind: str) -> str:
            tui._process_key(kind, "", no_key, poll_stdin=False)
            return tui._prompt.text

        # #1/#2 "First", #3/#4 "Second", then a branch under #2: #5/#6 "Alt".
        tui._run_stream_turn("First", poll_stdin=False)
        tui._run_stream_turn("Second", poll_stdin=False)
        tui._navigate_to_tree_node(2)
        tui._run_stream_turn("Alt", poll_stdin=False)
        assert tui._handle_slash("/help", no_key) is True

        # Every branch, in the order sent; the command is not there.
        tui._prompt.set_text("draft")
        assert [press("up") for _ in range(4)] == ["Alt", "Second", "First", "First"]
        assert [press("down") for _ in range(3)] == ["Second", "Alt", "draft"]

        # A fresh session starts with nothing to recall.
        assert tui._handle_slash("/clear", no_key) is True
        tui._prompt.clear()
        assert press("up") == ""


def test_tui_autosave_new_and_resume_restores_branches(
    tmp_path: object,
) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    sessions_dir = Path(str(tmp_path)) / "sessions"

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()
        replies = iter(["First answer.", "Branch answer.", "Continued answer."])

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            yield TextDelta(next(replies))
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]

        # Session 1: send Turn 1, /new (unsaved empty Session 2),
        # then /resume opens picker -> Enter resumes Session 1 -> Turn 2 on Session 1.
        keys = iter(
            [
                *keys_from_text("First question"),
                ("enter", ""),
                *keys_from_text("/new"),
                ("enter", ""),
                *keys_from_text("/resume"),
                ("enter", ""),
                ("enter", ""),
                *keys_from_text("Follow up"),
                ("enter", ""),
                ("ctrl+d", ""),
            ]
        )

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            sessions_dir=sessions_dir,
            out=out,
            key_reader=lambda: next(keys, ("eof", "")),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        output = out.getvalue()
        assert "Started new session." in output
        assert "Resumed session " in output

        # Only Session 1 exists on disk (the empty /new session left no file).
        ws_files = list((sessions_dir / encode_workspace_dir(ws)).glob("*.jsonl"))
        assert len(ws_files) == 1
        saved = list_sessions(sessions_dir, workspace=ws)
        assert len(saved) == 1
        assert saved[0].turn_count == 2
        assert tui.saved_session_id == saved[0].id
        assert [m["content"] for m in tui.messages] == [
            "First question",
            "First answer.",
            "Follow up",
            "Branch answer.",
        ]


def test_tui_warns_when_session_save_fails(tmp_path: object) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    sessions_dir = Path(str(tmp_path)) / "sessions"

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            yield TextDelta("Reply.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            sessions_dir=sessions_dir,
            out=out,
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )
        assert tui._session is not None

        def _fail_turn(*_args: object, **_kwargs: object) -> None:
            raise OSError("disk full")

        def _fail_head(*_args: object, **_kwargs: object) -> None:
            raise OSError("read-only fs")

        tui._session.append_turn = _fail_turn  # type: ignore[method-assign]
        tui._session.append_head = _fail_head  # type: ignore[method-assign]

        tui._run_stream_turn("Hello", poll_stdin=False)
        assert any(
            "[warning] Failed to save session: disk full" in e.text
            for e in tui._chat_entries
        )

        tui._navigate_to_tree_node(2)
        assert any(
            "[warning] Failed to save session: read-only fs" in e.text
            for e in tui._chat_entries
        )


def test_tui_clear_is_alias_of_new_and_keeps_old_session(tmp_path: object) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    sessions_dir = Path(str(tmp_path)) / "sessions"

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            yield TextDelta("Reply.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            sessions_dir=sessions_dir,
            out=io.StringIO(),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )

        def no_key() -> tuple[str, str]:
            return ("eof", "")

        # Nothing saved yet: no /resume hint.
        assert tui._handle_slash("/clear", no_key) is True
        assert not any("/resume" in e.text for e in tui._chat_entries)

        tui._run_stream_turn("Hello", poll_stdin=False)
        assert tui._session is not None
        first_id = tui._session.session_id

        hint = "Started new session. Previous session kept in /resume."
        for cmd, expect_hint in (("/clear", True), ("/new", False)):
            assert tui._handle_slash(cmd, no_key) is True
            assert tui.messages == []
            assert tui._tree.has_history() is False
            assert tui._session.session_id != first_id
            assert tui.last_total_tokens == 0
            # The second reset follows an unsaved empty session: no hint.
            assert any(hint in e.text for e in tui._chat_entries) is expect_hint
        # The old session is still on disk; the empty new ones left no file.
        assert [s.id for s in list_sessions(sessions_dir, workspace=ws)] == [first_id]

        # Ctrl+L does the same thing.
        tui._run_stream_turn("Again", poll_stdin=False)
        second_id = tui._session.session_id
        assert tui._handle_nav_key("ctrl+l") is True
        assert tui.messages == []
        assert tui._session.session_id not in (first_id, second_id)
        assert {s.id for s in list_sessions(sessions_dir, workspace=ws)} == {
            first_id,
            second_id,
        }


def test_tui_saves_prompt_progress_and_keeps_failed_prompt(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from potagent.providers.types import LlamaError
    from potagent.sessions import load_session

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    sessions_dir = Path(str(tmp_path)) / "sessions"

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws, checkpoint_interval=1e-9),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            sessions_dir=sessions_dir,
            out=io.StringIO(),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )
        assert tui._session is not None
        pending = tui._session.pending_path
        seen: list[list[str]] = []

        def _contents() -> list[str]:
            data = json.loads(pending.read_text(encoding="utf-8"))
            return [m["content"] for m in data["assistant"]["messages_delta"]]

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            seen.append(_contents())
            yield TextDelta("Streaming")
            yield TextDelta(" reply.")
            seen.append(_contents())
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]
        tui._run_stream_turn("Hello", poll_stdin=False)
        assert seen == [["Hello"], ["Hello", "Streaming reply."]]
        assert not pending.exists()

        def failing_stream(*_args: object, **_kwargs: object) -> object:
            raise LlamaError("server down")
            yield  # pragma: no cover

        client.stream_chat = failing_stream  # type: ignore[method-assign]
        tui._run_stream_turn("Retry me", poll_stdin=False)
        # The unanswered prompt leaves the context but stays in the tree.
        assert [m["content"] for m in tui.messages] == ["Hello", "Streaming reply."]
        loaded = load_session(tui._session.path)
        assert loaded.summary.turn_count == 2
        assert loaded.tree.nodes[3].user_text == "Retry me"
        assert loaded.tree.nodes[4].summary == "(empty reply) [error]"


def test_tui_tree_and_resume_restore_the_todo_list(tmp_path: object) -> None:
    from pathlib import Path

    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    sessions_dir = Path(str(tmp_path)) / "sessions"
    plan = json.dumps({"todos": [{"content": "Step one", "status": "in_progress"}]})

    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        step = 0

        def fake_stream(*_args: object, **_kwargs: object) -> object:
            nonlocal step
            step += 1
            if step == 1:
                yield ToolCallDelta(
                    index=0, id="t1", name="todo_write", arguments_delta=plan
                )
                yield StreamDone(finish_reason="tool_calls", usage=None)
                return
            yield TextDelta("Working on it.")
            yield StreamDone(finish_reason="stop", usage=None)

        client.stream_chat = fake_stream  # type: ignore[method-assign]

        tui = InlineTUI(
            config=Config(server_url=url, workspace=ws),
            client=client,
            server=server,
            models=models,
            active_model="qwen-local",
            n_ctx=16384,
            sessions_dir=sessions_dir,
            out=io.StringIO(),
            size_fn=lambda: (120, 32),
            clipboard_fn=lambda _t: None,
        )
        expected = [TodoItem("Step one", "in_progress")]
        tui._run_stream_turn("Plan it", poll_stdin=False)
        assert tui._todos == expected

        # #0 is before the call, #2 is the reply that made it
        tui._navigate_to_tree_node(0)
        assert tui._todos == []
        assert tui._tools.todos == []
        tui._navigate_to_tree_node(2)
        assert tui._todos == expected
        assert tui._tools.todos == expected

        assert tui._handle_slash("/new", lambda: ("eof", "")) is True
        assert tui._todos == []
        saved = list_sessions(sessions_dir, workspace=ws)
        tui._apply_loaded_session(load_session(saved[0].path))
        assert tui._todos == expected
        assert tui._tools.todos == expected
