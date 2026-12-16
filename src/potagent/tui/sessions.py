"""Session reset/resume and tree navigation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from potagent.images import message_text
from potagent.sessions import LoadedSession, SessionRecorder, load_session
from potagent.skills import collapse_skill_block
from potagent.tools.todo.todo_write import todos_from_messages
from potagent.tree import ConversationTree, TreeNode, summarize_text
from potagent.tui.attachments import prompt_text_from_content
from potagent.ui.ansi import DIM, RED, YELLOW
from potagent.ui.prompt import sanitize_prompt_text

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def _restore_todos(tui: InlineTUI) -> None:
    """Show the checklist the conversation's last todo_write call set."""
    todos = todos_from_messages(tui.messages)
    tui._todos = list(todos)
    tui._tools.set_todos(todos)


def start_new_session(tui: InlineTUI) -> None:
    """Start a fresh conversation tree and session recording (/clear, /new).

    The previous session file is left untouched, so it stays in /resume.
    """
    with tui._render_lock:
        prev_saved = tui._session is not None and tui._session.saved
        tui.messages = (
            [{"role": "system", "content": tui.config.system_prompt}]
            if tui.config.system_prompt
            else []
        )
        tui._tree = ConversationTree(system_messages=tui.messages)
        tui._session = (
            SessionRecorder(
                sessions_dir=tui._sessions_dir,
                workspace=tui.config.workspace,
                system_messages=tui.messages,
            )
            if tui._sessions_dir is not None
            else None
        )
        tui.last_total_tokens = 0
        tui.last_prompt_per_sec = None
        tui.last_tok_per_sec = None
        tui._chat_entries.clear()
        tui._next_entry_id = 1
        tui._todos.clear()
        tui._todos_collapsed = False
        tui._tools.clear_todos()
        tui._reset_view_caches()
        tui._init_banner()
        msg = "Started new session."
        if prev_saved:
            msg += " Previous session kept in /resume."
        tui._append_chat(tui._c(DIM, msg), "")


def apply_loaded_session(tui: InlineTUI, loaded: LoadedSession) -> None:
    """Restore tree, messages, chat entries, and session recorder from loaded data."""
    with tui._render_lock:
        tui._tree = loaded.tree
        if tui._sessions_dir is not None:
            tui._session = SessionRecorder.from_loaded(
                loaded, sessions_dir=tui._sessions_dir
            )
        elif loaded.summary.path.parent.parent.exists():
            tui._session = SessionRecorder.from_loaded(
                loaded, sessions_dir=loaded.summary.path.parent.parent
            )
        cur = tui._tree.get(tui._tree.current_id) or tui._tree.nodes[0]
        tui.messages = copy.deepcopy(cur.messages)
        tui._chat_entries = copy.deepcopy(cur.chat_entries)
        tui._next_entry_id = cur.next_entry_id
        _restore_todos(tui)
        tui.last_total_tokens = cur.total_tokens
        tui.last_prompt_per_sec = None
        tui.last_tok_per_sec = None
        tui._reset_view_caches()
        turns = loaded.summary.turn_count
        turns_lbl = "1 turn" if turns == 1 else f"{turns} turns"
        model_note = ""
        if loaded.summary.model and loaded.summary.model != tui.active_model:
            model_note = f" · saved with {loaded.summary.model}"
        notice = f"Resumed session {loaded.summary.id[:8]} ({turns_lbl}{model_note})."
        tui._append_chat(tui._c(DIM, notice), "")


def resume_session_path(tui: InlineTUI, path: Path) -> None:
    """Load a saved session file from disk and apply it to the TUI."""
    root_node = tui._tree.nodes.get(0)
    root_entries = (
        copy.deepcopy(root_node.chat_entries)
        if root_node is not None and root_node.chat_entries
        else copy.deepcopy(tui._chat_entries)
    )
    root_next_eid = root_node.next_entry_id if root_node is not None else 1
    try:
        loaded = load_session(
            path,
            root_entries=root_entries,
            root_next_entry_id=root_next_eid,
        )
    except (OSError, ValueError) as exc:
        tui._append_chat(tui._c(RED, f"[error] {exc}"), "")
        return
    apply_loaded_session(tui, loaded)


def _sent_user_content(tui: InlineTUI, user_node: TreeNode) -> list[Any] | None:
    """The content a user node's prompt was sent with, if it carried images.

    A user node holds the history before its prompt; the message itself is
    the next one in the history of the reply under it.
    """
    reply = tui._tree.get(user_node.children[0]) if user_node.children else None
    idx = len(user_node.messages)
    if reply is None or idx >= len(reply.messages):
        return None
    msg = reply.messages[idx]
    content = msg.get("content")
    if (
        msg.get("role") != "user"
        or not isinstance(content, list)
        or collapse_skill_block(message_text(msg)) != user_node.user_text
    ):
        return None
    return content


def prompt_text_for_node(tui: InlineTUI, user_node: TreeNode) -> str:
    """The prompt text a user node was sent from, its images back as chips."""
    sent = _sent_user_content(tui, user_node)
    if sent is not None:
        return prompt_text_from_content(tui, sent)
    # Prompts saved by older sessions may still contain tabs.
    return sanitize_prompt_text(user_node.user_text)


def navigate_to_tree_node(tui: InlineTUI, node_id: int) -> None:
    """Jump or branch to the selected /tree node and update prompt/messages."""
    target = tui._tree.get(node_id)
    if target is None:
        return
    dest_node, prefill = tui._tree.navigate(node_id)
    save_err: OSError | ValueError | None = None
    if tui._session is not None:
        try:
            tui._session.append_head(tui._tree.current_id)
        except (OSError, ValueError) as exc:
            save_err = exc
    with tui._render_lock:
        tui.messages = copy.deepcopy(dest_node.messages)
        tui._chat_entries = copy.deepcopy(dest_node.chat_entries)
        tui._next_entry_id = dest_node.next_entry_id
        _restore_todos(tui)
        tui.last_total_tokens = dest_node.total_tokens
        tui.last_prompt_per_sec = None
        tui.last_tok_per_sec = None
        tui._reset_view_caches()
        if prefill is not None:
            tui._prompt.set_text(prompt_text_for_node(tui, target))
            tui._append_chat(
                tui._c(
                    DIM,
                    f"Branching before #{target.id} (at #{dest_node.id}) — "
                    "edit prompt and press Enter.",
                ),
                "",
            )
        elif dest_node.kind == "root":
            tui._append_chat(
                tui._c(
                    DIM,
                    "Returned to session start (#0). Previous branches kept in /tree.",
                ),
                "",
            )
        else:
            tui._append_chat(
                tui._c(
                    DIM,
                    f"Switched to #{dest_node.id} "
                    f"({summarize_text(dest_node.summary)}). "
                    "Next message branches from here.",
                ),
                "",
            )
        if save_err is not None:
            tui._append_chat(
                tui._c(YELLOW, f"[warning] Failed to save session: {save_err}"), ""
            )
