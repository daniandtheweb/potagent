"""Conversation tree snapshots and non-destructive branch navigation."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Literal

NodeKind = Literal["root", "user", "assistant", "compaction"]


@dataclass
class ChatEntry:
    """Single chat entry supporting user bands, thinking, and full tool calls."""

    kind: str
    text: str
    entry_id: int = 0
    collapsed: bool = False
    tool_name: str = ""
    tool_args: str = ""
    tool_output: str = ""
    tool_status: str = ""
    tool_elapsed: float | None = None
    title: str = ""


def summarize_text(text: str, *, fallback: str = "(empty)") -> str:
    """Return a single-line collapsed summary of the first non-empty line."""
    for raw_line in text.splitlines():
        collapsed = " ".join(raw_line.split()).strip()
        if collapsed:
            return collapsed
    return fallback


def summarize_turn(text: str, tool_count: int) -> str:
    """One-line summary of a reply: its text, else its tool calls."""
    if text.strip():
        return summarize_text(text)
    if tool_count > 0:
        return "(1 tool call)" if tool_count == 1 else f"({tool_count} tool calls)"
    return "(empty reply)"


@dataclass(slots=True)
class TreeNode:
    """Single node in the non-destructive conversation tree."""

    id: int
    parent_id: int | None
    kind: NodeKind
    summary: str
    user_text: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    chat_entries: list[ChatEntry] = field(default_factory=list)
    next_entry_id: int = 1
    total_tokens: int = 0
    model: str | None = None
    tool_count: int = 0
    created_at: float = 0.0
    children: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TreeRow:
    """Flattened visual row for rendering and filtering the conversation tree."""

    node: TreeNode
    connector: str
    is_current: bool
    on_active_path: bool


class ConversationTree:
    """Tracks conversation turns and lets users rewind or branch to any node."""

    def __init__(
        self,
        *,
        system_messages: list[dict[str, Any]] | None = None,
        root_entries: list[ChatEntry] | None = None,
        next_entry_id: int = 1,
        created_at: float | None = None,
    ) -> None:
        ts = time.time() if created_at is None else created_at
        root = TreeNode(
            id=0,
            parent_id=None,
            kind="root",
            summary="Session start",
            messages=copy.deepcopy(system_messages) if system_messages else [],
            chat_entries=copy.deepcopy(root_entries) if root_entries else [],
            next_entry_id=next_entry_id,
            created_at=ts,
        )
        self.nodes: dict[int, TreeNode] = {0: root}
        self.current_id: int = 0
        self.latest_id: int = 0
        self._next_id: int = 1

    def set_root_snapshot(
        self,
        *,
        messages: list[dict[str, Any]],
        chat_entries: list[ChatEntry],
        next_entry_id: int,
    ) -> None:
        """Update root node #0 snapshot (e.g. after rendering the initial banner)."""
        root = self.nodes[0]
        root.messages = copy.deepcopy(messages)
        root.chat_entries = copy.deepcopy(chat_entries)
        root.next_entry_id = next_entry_id

    def get(self, node_id: int) -> TreeNode | None:
        """Return node by ID if present."""
        return self.nodes.get(node_id)

    def active_path_ids(self) -> set[int]:
        """Return node IDs along the path from root #0 to current_id."""
        path: set[int] = set()
        cur: int | None = self.current_id
        while cur is not None and cur not in path:
            node = self.nodes.get(cur)
            if node is None:
                break
            path.add(cur)
            cur = node.parent_id
        return path

    def branch_count(self) -> int:
        """Return the number of leaf branches in the tree."""
        return sum(1 for n in self.nodes.values() if not n.children)

    def has_history(self) -> bool:
        """Return True once at least one turn has been recorded beyond root #0."""
        return len(self.nodes) > 1

    def sent_prompts(self) -> list[TreeNode]:
        """The user nodes of every branch, in the order their prompts were sent.

        A prompt sent again right after itself, as when retrying it on a new
        branch, is listed once.
        """
        prompts: list[TreeNode] = []
        for node_id in sorted(self.nodes):
            node = self.nodes[node_id]
            if node.kind != "user" or not node.user_text:
                continue
            if prompts and prompts[-1].user_text == node.user_text:
                continue
            prompts.append(node)
        return prompts

    def _resolve_parent(self) -> TreeNode:
        parent = self.nodes.get(self.current_id)
        if parent is None:
            parent = self.nodes[0]
            self.current_id = 0
        return parent

    def begin_turn(
        self,
        *,
        user_text: str,
        model: str | None = None,
        created_at: float | None = None,
    ) -> tuple[TreeNode, int]:
        """Add a prompt's user node under current_id and reserve its reply's ID.

        current_id stays on the parent until finish_turn adds the reply.
        """
        parent = self._resolve_parent()
        ts = time.time() if created_at is None else created_at
        user_id = self._next_id
        self._next_id += 2

        user_node = TreeNode(
            id=user_id,
            parent_id=parent.id,
            kind="user",
            summary=summarize_text(user_text, fallback="(empty prompt)"),
            user_text=user_text,
            messages=copy.deepcopy(parent.messages),
            chat_entries=copy.deepcopy(parent.chat_entries),
            next_entry_id=parent.next_entry_id,
            total_tokens=parent.total_tokens,
            model=model,
            created_at=ts,
        )
        parent.children.append(user_id)
        self.nodes[user_id] = user_node
        return user_node, user_id + 1

    def finish_turn(
        self,
        user_node: TreeNode,
        reply_id: int,
        *,
        assistant_summary: str,
        messages: list[dict[str, Any]],
        chat_entries: list[ChatEntry],
        next_entry_id: int,
        total_tokens: int = 0,
        model: str | None = None,
        tool_count: int = 0,
        created_at: float | None = None,
    ) -> TreeNode:
        """Add the reply node begun by begin_turn and advance current_id to it."""
        assistant_node = TreeNode(
            id=reply_id,
            parent_id=user_node.id,
            kind="assistant",
            summary=summarize_text(assistant_summary, fallback="(empty reply)"),
            messages=copy.deepcopy(messages),
            chat_entries=copy.deepcopy(chat_entries),
            next_entry_id=next_entry_id,
            total_tokens=total_tokens,
            model=model,
            tool_count=tool_count,
            created_at=time.time() if created_at is None else created_at,
        )
        user_node.children.append(reply_id)
        self.nodes[reply_id] = assistant_node
        self.current_id = reply_id
        self.latest_id = reply_id
        return assistant_node

    def record_turn(
        self,
        *,
        user_text: str,
        assistant_summary: str,
        messages: list[dict[str, Any]],
        chat_entries: list[ChatEntry],
        next_entry_id: int,
        total_tokens: int = 0,
        model: str | None = None,
        tool_count: int = 0,
        created_at: float | None = None,
    ) -> tuple[TreeNode, TreeNode]:
        """Append user + assistant nodes under current_id and advance current_id."""
        user_node, reply_id = self.begin_turn(
            user_text=user_text, model=model, created_at=created_at
        )
        assistant_node = self.finish_turn(
            user_node,
            reply_id,
            assistant_summary=assistant_summary,
            messages=messages,
            chat_entries=chat_entries,
            next_entry_id=next_entry_id,
            total_tokens=total_tokens,
            model=model,
            tool_count=tool_count,
            created_at=user_node.created_at,
        )
        return user_node, assistant_node

    def record_compaction(
        self,
        *,
        summary: str,
        messages: list[dict[str, Any]],
        chat_entries: list[ChatEntry],
        next_entry_id: int,
        total_tokens: int = 0,
        model: str | None = None,
        created_at: float | None = None,
    ) -> TreeNode:
        """Append a compaction checkpoint node under current_id and advance head."""
        parent = self._resolve_parent()

        ts = time.time() if created_at is None else created_at
        node_id = self._next_id
        self._next_id += 1
        node = TreeNode(
            id=node_id,
            parent_id=parent.id,
            kind="compaction",
            summary=summarize_text(summary, fallback="Compacted context"),
            messages=copy.deepcopy(messages),
            chat_entries=copy.deepcopy(chat_entries),
            next_entry_id=next_entry_id,
            total_tokens=total_tokens,
            model=model,
            created_at=ts,
        )
        parent.children.append(node_id)
        self.nodes[node_id] = node
        self.current_id = node_id
        self.latest_id = node_id
        return node

    def navigate(self, node_id: int) -> tuple[TreeNode, str | None]:
        """Move current_id to node_id (or its parent + prefill when kind == 'user')."""
        target = self.nodes.get(node_id)
        if target is None:
            raise KeyError(f"Unknown tree node id: {node_id}")

        if target.kind == "user" and target.parent_id is not None:
            parent = self.nodes[target.parent_id]
            self.current_id = parent.id
            return parent, target.user_text

        self.current_id = target.id
        return target, None

    def flatten(self) -> list[TreeRow]:
        """Flatten the tree in pre-order DFS with Unicode box-drawing connectors."""
        active = self.active_path_ids()
        rows: list[TreeRow] = []

        # Iterative DFS: a long linear session nests two levels per turn, which
        # would exceed Python's recursion limit after a few hundred turns.
        stack: list[tuple[int, str, bool, int]] = [(0, "", True, 0)]
        while stack:
            node_id, prefix, is_last, depth = stack.pop()
            node = self.nodes[node_id]
            if depth == 0:
                connector = ""
                child_prefix = ""
            else:
                connector = f"{prefix}{'└─ ' if is_last else '├─ '}"
                child_prefix = f"{prefix}{'   ' if is_last else '│  '}"

            rows.append(
                TreeRow(
                    node=node,
                    connector=connector,
                    is_current=(node.id == self.current_id),
                    on_active_path=(node.id in active),
                )
            )
            child_ids = node.children
            last_idx = len(child_ids) - 1
            for idx in range(last_idx, -1, -1):
                stack.append((child_ids[idx], child_prefix, idx == last_idx, depth + 1))
        return rows
