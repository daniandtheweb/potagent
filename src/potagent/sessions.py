"""Append-only JSONL chat session persistence, crash recovery, and resumption."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Container, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from potagent.agent import close_dangling_tool_calls
from potagent.tree import (
    ChatEntry,
    ConversationTree,
    TreeNode,
    summarize_text,
    summarize_turn,
)

_SESSION_VERSION = 1


def encode_workspace_dir(workspace: Path) -> str:
    """Encode an absolute workspace path into a unique, safe directory name.

    The readable part alone is lossy ("/tmp/my-app" and "/tmp/my/app" both
    become "-tmp-my-app"), so a short hash of the full path is appended.
    """
    resolved = str(workspace.resolve())
    # Keep the tail (the most specific part) and avoid a hidden directory.
    slug = re.sub(r"[^A-Za-z0-9._-]", "-", resolved)[-80:].lstrip(".")
    digest = hashlib.sha256(resolved.encode("utf-8", "surrogateescape")).hexdigest()
    return f"{slug}-{digest[:10]}"


def serialize_chat_entry(entry: ChatEntry) -> dict[str, Any]:
    """Convert a ChatEntry into a compact JSON-serializable dict."""
    out: dict[str, Any] = {"kind": entry.kind, "text": entry.text}
    if entry.entry_id:
        out["entry_id"] = entry.entry_id
    if entry.collapsed:
        out["collapsed"] = True
    if entry.tool_name:
        out["tool_name"] = entry.tool_name
    if entry.tool_args:
        out["tool_args"] = entry.tool_args
    if entry.tool_output:
        out["tool_output"] = entry.tool_output
    if entry.tool_status:
        out["tool_status"] = entry.tool_status
    if entry.tool_elapsed is not None:
        out["tool_elapsed"] = entry.tool_elapsed
    if entry.title:
        out["title"] = entry.title
    return out


def deserialize_chat_entry(data: Mapping[str, Any]) -> ChatEntry:
    """Restore a ChatEntry from a JSON object."""
    return ChatEntry(
        kind=str(data.get("kind") or "normal"),
        text=str(data.get("text") or ""),
        entry_id=int(data.get("entry_id") or 0),
        collapsed=bool(data.get("collapsed", False)),
        tool_name=str(data.get("tool_name") or ""),
        tool_args=str(data.get("tool_args") or ""),
        tool_output=str(data.get("tool_output") or ""),
        tool_status=str(data.get("tool_status") or ""),
        tool_elapsed=_opt_float(data.get("tool_elapsed")),
        title=str(data.get("title") or ""),
    )


def format_relative_time(ts: float, *, now: float | None = None) -> str:
    """Format a Unix timestamp cleanly as a short relative age or ISO date."""
    if ts <= 0:
        return "unknown"
    ref = time.time() if now is None else now
    diff = max(0.0, ref - ts)
    if diff < 60:
        return "just now"
    if diff < 3600:
        return f"{int(diff // 60)}m ago"
    if diff < 86400:
        return f"{int(diff // 3600)}h ago"
    if diff < 7 * 86400:
        return f"{int(diff // 86400)}d ago"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Metadata summary for a saved JSONL chat session."""

    id: str
    path: Path
    workspace: str
    created_at: float
    updated_at: float
    turn_count: int
    branch_count: int
    model: str | None = None
    current_id: int = 0
    total_tokens: int = 0


@dataclass(slots=True)
class LoadedSession:
    """Fully reconstructed session ready for resumption in CLI or TUI."""

    summary: SessionSummary
    tree: ConversationTree
    system_messages: list[dict[str, Any]]
    # Records of a turn recovered from the pending file, not yet in the log
    pending_records: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class TurnProgress:
    """A turn in progress, as backed up by SessionRecorder.save_progress.

    The deltas hold what the turn has finished so far; the partial fields
    hold the step still streaming, which is not in them yet.
    """

    user_node: TreeNode
    reply_id: int
    messages_delta: list[dict[str, Any]]
    chat_entries_delta: list[ChatEntry]
    next_entry_id: int
    last_text: str = ""
    partial_reasoning: str = ""
    partial_text: str = ""
    thinking_collapsed: bool = False
    total_tokens: int = 0
    model: str | None = None
    tool_count: int = 0
    messages_snapshot: list[dict[str, Any]] | None = None


def _interrupted_entry(entry: ChatEntry) -> ChatEntry:
    if entry.kind != "tool" or entry.tool_status != "running":
        return entry
    output = f"{entry.tool_output}\n" if entry.tool_output else ""
    return dataclasses.replace(
        entry, tool_status="error", tool_output=f"{output}[interrupted]"
    )


class SessionRecorder:
    """Session file writer: finished turns are appended to the JSONL log.

    The turn in progress is kept in a pending file beside the log, replaced
    whole on each save: written when the prompt is sent and periodically
    while the reply streams, then dropped once the finished turn is appended.
    A pending file left by a crash is recovered by load_session.
    """

    def __init__(
        self,
        *,
        sessions_dir: Path,
        workspace: Path,
        session_id: str | None = None,
        path: Path | None = None,
        system_messages: list[dict[str, Any]] | None = None,
        saved: bool = False,
        created_at: float | None = None,
        recovered: list[dict[str, Any]] | None = None,
    ) -> None:
        self.sessions_dir = sessions_dir
        self.workspace = workspace.resolve()
        self.session_id = session_id or str(uuid.uuid4())
        self.path = path or (
            sessions_dir
            / encode_workspace_dir(self.workspace)
            / f"{self.session_id}.jsonl"
        )
        self.system_messages = copy.deepcopy(system_messages) if system_messages else []
        self.saved = saved
        self.created_at = time.time() if created_at is None else created_at
        # Records of a crashed turn, moved into the log before the next write
        self._recovered = list(recovered) if recovered else []

    @classmethod
    def from_loaded(
        cls,
        loaded: LoadedSession,
        *,
        sessions_dir: Path,
    ) -> SessionRecorder:
        """Create a SessionRecorder attached to an existing resumed session file."""
        return cls(
            sessions_dir=sessions_dir,
            workspace=Path(loaded.summary.workspace),
            session_id=loaded.summary.id,
            path=loaded.summary.path,
            system_messages=loaded.system_messages,
            saved=True,
            created_at=loaded.summary.created_at,
            recovered=loaded.pending_records,
        )

    @property
    def pending_path(self) -> Path:
        return pending_path(self.path)

    def _append_records(self, *objs: Mapping[str, Any]) -> None:
        data = b"".join(_encode_json(obj) + b"\n" for obj in objs)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as fh:
            # A line cut short by a crash would swallow the next record.
            if fh.seek(0, os.SEEK_END) > 0:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    data = b"\n" + data
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())

    def _prepare_write(self) -> None:
        """Write the header and any recovered turn before the first new record."""
        if not self.saved:
            iso = datetime.fromtimestamp(self.created_at, tz=UTC).isoformat()
            self._append_records(
                {
                    "type": "session",
                    "version": _SESSION_VERSION,
                    "id": self.session_id,
                    "workspace": str(self.workspace),
                    "created_at": self.created_at,
                    "created_iso": iso,
                    "system_messages": self.system_messages,
                }
            )
            self.saved = True
        if self._recovered:
            self._append_records(*self._recovered)
            self._recovered = []
            self.pending_path.unlink(missing_ok=True)

    def save_pending(
        self,
        user_node: TreeNode,
        assistant_node: TreeNode,
        *,
        messages_delta: list[dict[str, Any]],
        chat_entries_delta: list[ChatEntry],
        messages_snapshot: list[dict[str, Any]] | None = None,
    ) -> None:
        """Back up the turn in progress, replacing the previous backup."""
        self._prepare_write()
        data = _encode_json(
            {
                "type": "pending",
                "version": _SESSION_VERSION,
                "user": _user_record(user_node),
                "assistant": _assistant_record(
                    assistant_node,
                    messages_delta=messages_delta,
                    chat_entries_delta=chat_entries_delta,
                    messages_snapshot=messages_snapshot,
                ),
            }
        )
        target = self.pending_path
        tmp = target.with_name(f"{target.name}.tmp")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)

    def save_progress(self, progress: TurnProgress) -> None:
        """Back up a turn in progress as a valid conversation to resume from.

        The streaming step is added as it stands, tool calls still without
        a result get a placeholder one, and running tools show as interrupted.
        """
        delta = list(progress.messages_delta)
        snapshot = (
            list(progress.messages_snapshot)
            if progress.messages_snapshot is not None
            else None
        )
        entries = [_interrupted_entry(e) for e in progress.chat_entries_delta]
        next_eid = progress.next_entry_id
        if progress.partial_reasoning:
            entries.append(
                ChatEntry(
                    kind="thinking",
                    text=progress.partial_reasoning,
                    entry_id=next_eid,
                    collapsed=progress.thinking_collapsed,
                )
            )
            next_eid += 1
        if progress.partial_text:
            partial_msg = {"role": "assistant", "content": progress.partial_text}
            delta.append(partial_msg)
            if snapshot is not None:
                snapshot.append(partial_msg)
            entries.append(
                ChatEntry(
                    kind="assistant", text=progress.partial_text, entry_id=next_eid
                )
            )
            next_eid += 1
        note = "[interrupted: no result saved]"
        close_dangling_tool_calls(delta, note=note)
        if snapshot is not None:
            close_dangling_tool_calls(snapshot, note=note)
        reply = TreeNode(
            id=progress.reply_id,
            parent_id=progress.user_node.id,
            kind="assistant",
            summary=summarize_turn(
                progress.partial_text or progress.last_text, progress.tool_count
            ),
            next_entry_id=next_eid,
            total_tokens=progress.total_tokens,
            model=progress.model,
            tool_count=progress.tool_count,
            created_at=time.time(),
        )
        self.save_pending(
            progress.user_node,
            reply,
            messages_delta=delta,
            chat_entries_delta=entries,
            messages_snapshot=snapshot,
        )

    def append_turn(
        self,
        user_node: TreeNode,
        assistant_node: TreeNode,
        *,
        messages_delta: list[dict[str, Any]],
        chat_entries_delta: list[ChatEntry],
        messages_snapshot: list[dict[str, Any]] | None = None,
    ) -> None:
        """Append a finished turn, lazily creating the file, and drop its backup."""
        self._prepare_write()
        self._append_records(
            _user_record(user_node),
            _assistant_record(
                assistant_node,
                messages_delta=messages_delta,
                chat_entries_delta=chat_entries_delta,
                messages_snapshot=messages_snapshot,
            ),
        )
        self.pending_path.unlink(missing_ok=True)

    def append_compaction(
        self,
        node: TreeNode,
        *,
        chat_entries_delta: list[ChatEntry],
    ) -> None:
        """Append a compaction checkpoint node record."""
        self._prepare_write()
        self._append_records(
            {
                "type": "node",
                "id": node.id,
                "parent_id": node.parent_id,
                "kind": "compaction",
                "summary": node.summary,
                "messages_snapshot": node.messages,
                "chat_entries_delta": [
                    serialize_chat_entry(e) for e in chat_entries_delta
                ],
                "next_entry_id": node.next_entry_id,
                "total_tokens": node.total_tokens,
                "model": node.model,
                "created_at": node.created_at,
            }
        )

    def append_head(self, current_id: int) -> None:
        """Record active tree navigation head changes when a session is saved."""
        if not self.saved:
            return
        self._prepare_write()
        self._append_records(
            {
                "type": "head",
                "current_id": current_id,
                "timestamp": time.time(),
            }
        )


def pending_path(path: Path) -> Path:
    """Path of the file holding a session's turn in progress."""
    return path.with_name(f"{path.stem}.pending.json")


def _encode_json(obj: Mapping[str, Any]) -> bytes:
    """UTF-8 JSON; text with lone surrogates (not valid UTF-8) is escaped."""
    try:
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(obj).encode("ascii")


def _user_record(node: TreeNode) -> dict[str, Any]:
    return {
        "type": "node",
        "id": node.id,
        "parent_id": node.parent_id,
        "kind": "user",
        "summary": node.summary,
        "user_text": node.user_text,
        "model": node.model,
        "created_at": node.created_at,
    }


def _assistant_record(
    node: TreeNode,
    *,
    messages_delta: list[dict[str, Any]],
    chat_entries_delta: list[ChatEntry],
    messages_snapshot: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "type": "node",
        "id": node.id,
        "parent_id": node.parent_id,
        "kind": "assistant",
        "summary": node.summary,
        "messages_delta": messages_delta,
        "chat_entries_delta": [serialize_chat_entry(e) for e in chat_entries_delta],
        "next_entry_id": node.next_entry_id,
        "total_tokens": node.total_tokens,
        "model": node.model,
        "tool_count": node.tool_count,
        "created_at": node.created_at,
    }
    if messages_snapshot is not None:
        rec["messages_snapshot"] = messages_snapshot
    return rec


def _pending_records(path: Path, known_ids: Container[int]) -> list[dict[str, Any]]:
    """Node records of a turn left in the pending file and missing from the log."""
    try:
        raw = pending_path(path).read_text(encoding="utf-8", errors="replace")
        data = json.loads(raw)
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    user, reply = data.get("user"), data.get("assistant")
    if not isinstance(user, dict) or not isinstance(reply, dict):
        return []
    if not _is_int(reply.get("id")) or reply["id"] in known_ids:
        return []
    summary = str(reply.get("summary") or "(empty reply)")
    reply = {**reply, "summary": f"{summary} [incomplete]"}
    return [reply] if user.get("id") in known_ids else [user, reply]


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _opt_int(val: Any) -> int:
    return val if _is_int(val) else 0


def _opt_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _deserialize_messages(raw: Any) -> list[dict[str, Any]] | None:
    if not isinstance(raw, list):
        return None
    return [dict(m) for m in raw if isinstance(m, Mapping)]


def _combine_entries(
    parent: TreeNode,
    rec: Mapping[str, Any],
    root_next_entry_id: int,
) -> tuple[list[ChatEntry], int]:
    raw_delta = rec.get("chat_entries_delta")
    ent_delta = (
        [deserialize_chat_entry(e) for e in raw_delta if isinstance(e, Mapping)]
        if isinstance(raw_delta, list)
        else []
    )
    combined = copy.deepcopy(parent.chat_entries) + ent_delta
    max_eid = max((e.entry_id for e in combined), default=0)
    rec_next_eid = int(rec.get("next_entry_id") or 1)
    next_eid = max(rec_next_eid, max_eid + 1, root_next_entry_id)
    return combined, next_eid


def _iter_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return records
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def _leaf_count(children_map: Mapping[int, list[int]]) -> int:
    if not children_map:
        return 1
    return sum(1 for kids in children_map.values() if not kids)


@dataclass(slots=True)
class _SummaryAcc:
    """Accumulator for streaming JSONL session summary metadata."""

    session_id: str
    workspace: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    has_header: bool = False
    turn_count: int = 0
    latest_model: str | None = None
    current_id: int = 0
    total_tokens: int = 0
    children_map: dict[int, list[int]] = field(default_factory=lambda: {0: []})
    tokens_by_id: dict[int, int] = field(default_factory=lambda: {0: 0})
    models_by_id: dict[int, str | None] = field(default_factory=dict)

    def _apply_session(self, rec: Mapping[str, Any]) -> None:
        self.has_header = True
        self.session_id = str(rec.get("id") or self.session_id)
        self.workspace = str(rec.get("workspace") or "")
        if (ts := _opt_float(rec.get("created_at"))) is not None:
            self.created_at = ts
            self.updated_at = max(self.updated_at, ts)

    def _apply_node(self, rec: Mapping[str, Any]) -> None:
        nid = rec.get("id")
        if not _is_int(nid):
            return
        self.children_map.setdefault(nid, [])
        pid = rec.get("parent_id")
        if _is_int(pid):
            self.children_map.setdefault(pid, []).append(nid)
        if (ts := _opt_float(rec.get("created_at"))) is not None:
            self.updated_at = max(self.updated_at, ts)
        model = rec.get("model")
        model_str = str(model) if model else None
        if model_str:
            self.latest_model = model_str
            self.models_by_id[nid] = model_str
        kind = rec.get("kind")
        if kind in ("assistant", "compaction"):
            if kind == "assistant":
                self.turn_count += 1
            self.current_id = nid
            toks = int(rec.get("total_tokens") or 0)
            self.tokens_by_id[nid] = toks
            self.total_tokens = toks

    def _apply_head(self, rec: Mapping[str, Any]) -> None:
        cid = rec.get("current_id")
        if _is_int(cid) and cid in self.children_map:
            self.current_id = cid
        if (ts := _opt_float(rec.get("timestamp"))) is not None:
            self.updated_at = max(self.updated_at, ts)

    def apply(self, rec: Mapping[str, Any]) -> None:
        match rec.get("type"):
            case "session":
                self._apply_session(rec)
            case "node":
                self._apply_node(rec)
            case "head":
                self._apply_head(rec)


def read_session_summary(path: Path) -> SessionSummary | None:
    """Read metadata summary from a saved JSONL session file."""
    records = _iter_jsonl_records(path)
    if not records:
        return None

    acc = _SummaryAcc(session_id=path.stem)
    for rec in records:
        acc.apply(rec)
    for rec in _pending_records(path, acc.children_map):
        acc.apply(rec)

    if not acc.has_header or acc.turn_count == 0:
        return None

    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    updated_at = acc.updated_at if acc.updated_at > 0 else mtime
    created_at = acc.created_at if acc.created_at > 0 else updated_at

    return SessionSummary(
        id=acc.session_id,
        path=path,
        workspace=acc.workspace,
        created_at=created_at,
        updated_at=updated_at,
        turn_count=acc.turn_count,
        branch_count=_leaf_count(acc.children_map),
        model=acc.models_by_id.get(acc.current_id) or acc.latest_model,
        current_id=acc.current_id,
        total_tokens=acc.tokens_by_id.get(acc.current_id, acc.total_tokens),
    )


def list_sessions(
    sessions_dir: Path,
    *,
    workspace: Path | None = None,
    all_workspaces: bool = False,
) -> list[SessionSummary]:
    """List saved sessions sorted newest-first."""
    if not sessions_dir.is_dir():
        return []

    paths: list[Path]
    if all_workspaces or workspace is None:
        paths = list(sessions_dir.glob("*/*.jsonl")) + list(
            sessions_dir.glob("*.jsonl")
        )
    else:
        ws_dir = sessions_dir / encode_workspace_dir(workspace)
        paths = list(ws_dir.glob("*.jsonl")) if ws_dir.is_dir() else []

    summaries: list[SessionSummary] = []
    seen: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        summary = read_session_summary(p)
        if summary is not None:
            summaries.append(summary)

    summaries.sort(key=lambda s: s.updated_at, reverse=True)
    return summaries


def _match_session_files(candidates: list[Path], needle: str) -> Path | None:
    for p in candidates:
        if p.stem == needle:
            return p.resolve()
    low = needle.lower()
    pref = [p for p in candidates if p.stem.lower().startswith(low)]
    if len(pref) == 1:
        return pref[0].resolve()
    if len(pref) > 1:
        ids = ", ".join(p.stem[:12] for p in sorted(pref)[:5])
        raise ValueError(f"Ambiguous session ID {needle!r}; matches: {ids}")
    return None


def resolve_session_path(
    sessions_dir: Path,
    target: str,
    *,
    workspace: Path | None = None,
) -> Path:
    """Resolve a session file path from an ID, unique prefix, or filesystem path."""
    needle = target.strip()
    if not needle:
        raise FileNotFoundError("Empty session identifier")

    direct = Path(needle).expanduser()
    if direct.is_file():
        return direct.resolve()

    if sessions_dir.is_dir():
        if workspace is not None:
            ws_dir = sessions_dir / encode_workspace_dir(workspace)
            if ws_dir.is_dir():
                ws_files = sorted(ws_dir.glob("*.jsonl"))
                found = _match_session_files(ws_files, needle)
                if found is not None:
                    return found

        all_files = sorted(
            list(sessions_dir.glob("*/*.jsonl")) + list(sessions_dir.glob("*.jsonl"))
        )
        found = _match_session_files(all_files, needle)
        if found is not None:
            return found

    raise FileNotFoundError(f"No saved session found matching {target!r}")


def _build_user_node(
    nid: int,
    parent: TreeNode,
    rec: Mapping[str, Any],
    *,
    model: str | None,
    ts: float,
) -> TreeNode:
    user_text = str(rec.get("user_text") or "")
    summary = str(
        rec.get("summary") or summarize_text(user_text, fallback="(empty prompt)")
    )
    return TreeNode(
        id=nid,
        parent_id=parent.id,
        kind="user",
        summary=summary,
        user_text=user_text,
        messages=copy.deepcopy(parent.messages),
        chat_entries=copy.deepcopy(parent.chat_entries),
        next_entry_id=parent.next_entry_id,
        total_tokens=parent.total_tokens,
        model=model,
        created_at=ts,
    )


def _build_assistant_node(
    nid: int,
    parent: TreeNode,
    rec: Mapping[str, Any],
    *,
    model: str | None,
    ts: float,
    root_next_entry_id: int,
) -> TreeNode:
    combined_entries, next_eid = _combine_entries(parent, rec, root_next_entry_id)
    snap = _deserialize_messages(rec.get("messages_snapshot"))
    if snap is not None:
        node_messages = snap
    else:
        msg_delta = _deserialize_messages(rec.get("messages_delta")) or []
        node_messages = copy.deepcopy(parent.messages) + msg_delta
    return TreeNode(
        id=nid,
        parent_id=parent.id,
        kind="assistant",
        summary=str(rec.get("summary") or "(empty reply)"),
        messages=node_messages,
        chat_entries=combined_entries,
        next_entry_id=next_eid,
        total_tokens=_opt_int(rec.get("total_tokens")),
        model=model,
        tool_count=_opt_int(rec.get("tool_count")),
        created_at=ts,
    )


def _build_compaction_node(
    nid: int,
    parent: TreeNode,
    rec: Mapping[str, Any],
    *,
    model: str | None,
    ts: float,
    root_next_entry_id: int,
) -> TreeNode:
    combined_entries, next_eid = _combine_entries(parent, rec, root_next_entry_id)
    snap = _deserialize_messages(rec.get("messages_snapshot"))
    node_messages = snap if snap is not None else copy.deepcopy(parent.messages)
    return TreeNode(
        id=nid,
        parent_id=parent.id,
        kind="compaction",
        summary=str(rec.get("summary") or "Compacted context"),
        messages=node_messages,
        chat_entries=combined_entries,
        next_entry_id=next_eid,
        total_tokens=_opt_int(rec.get("total_tokens")),
        model=model,
        created_at=ts,
    )


def _replay_node_record(
    tree: ConversationTree,
    rec: Mapping[str, Any],
    *,
    updated_at: float,
    root_next_entry_id: int,
) -> tuple[float, str | None, int]:
    nid = rec.get("id")
    if not _is_int(nid) or nid <= 0:
        return updated_at, None, 0
    pid_raw = rec.get("parent_id")
    pid = pid_raw if _is_int(pid_raw) and pid_raw in tree.nodes else 0
    parent = tree.nodes[pid]
    kind = str(rec.get("kind") or "")
    ts = _opt_float(rec.get("created_at"))
    new_updated = max(updated_at, ts) if ts is not None else updated_at
    resolved_ts = ts if ts is not None else updated_at
    model = str(rec["model"]) if rec.get("model") else None

    turn_inc = 0
    if kind == "user":
        node = _build_user_node(nid, parent, rec, model=model, ts=resolved_ts)
    elif kind == "assistant":
        turn_inc = 1
        node = _build_assistant_node(
            nid,
            parent,
            rec,
            model=model,
            ts=resolved_ts,
            root_next_entry_id=root_next_entry_id,
        )
        tree.latest_id = nid
        tree.current_id = nid
    elif kind == "compaction":
        node = _build_compaction_node(
            nid,
            parent,
            rec,
            model=model,
            ts=resolved_ts,
            root_next_entry_id=root_next_entry_id,
        )
        tree.latest_id = nid
        tree.current_id = nid
    else:
        return new_updated, model, 0

    if nid not in parent.children:
        parent.children.append(nid)
    tree.nodes[nid] = node
    tree._next_id = max(tree._next_id, nid + 1)
    return new_updated, model, turn_inc


def load_session(
    path: Path,
    *,
    root_entries: list[ChatEntry] | None = None,
    root_next_entry_id: int = 1,
) -> LoadedSession:
    """Reconstruct a full ConversationTree and SessionSummary from a JSONL file."""
    records = _iter_jsonl_records(path)
    if not records:
        raise ValueError(f"Empty or unreadable session file: {path}")

    header = next((r for r in records if r.get("type") == "session"), None)
    if header is None:
        raise ValueError(f"Missing session header in {path}")

    session_id = str(header.get("id") or path.stem)
    workspace = str(header.get("workspace") or "")
    created_at = _opt_float(header.get("created_at")) or 0.0
    system_messages = _deserialize_messages(header.get("system_messages")) or []

    tree = ConversationTree(
        system_messages=system_messages,
        root_entries=root_entries,
        next_entry_id=root_next_entry_id,
        created_at=created_at or None,
    )

    updated_at = created_at
    latest_model: str | None = None
    turn_count = 0

    for rec in records:
        match rec.get("type"):
            case "node":
                updated_at, model, inc = _replay_node_record(
                    tree,
                    rec,
                    updated_at=updated_at,
                    root_next_entry_id=root_next_entry_id,
                )
                if model:
                    latest_model = model
                turn_count += inc
            case "head":
                cid = rec.get("current_id")
                if _is_int(cid) and cid in tree.nodes:
                    tree.current_id = cid
                if (ts := _opt_float(rec.get("timestamp"))) is not None:
                    updated_at = max(updated_at, ts)

    pending = _pending_records(path, tree.nodes)
    for rec in pending:
        updated_at, model, inc = _replay_node_record(
            tree,
            rec,
            updated_at=updated_at,
            root_next_entry_id=root_next_entry_id,
        )
        if model:
            latest_model = model
        turn_count += inc

    if updated_at <= 0:
        try:
            updated_at = path.stat().st_mtime
        except OSError:
            updated_at = time.time()
    if created_at <= 0:
        created_at = updated_at

    cur_node = tree.get(tree.current_id) or tree.nodes[0]
    summary = SessionSummary(
        id=session_id,
        path=path,
        workspace=workspace,
        created_at=created_at,
        updated_at=updated_at,
        turn_count=turn_count,
        branch_count=tree.branch_count(),
        model=cur_node.model or latest_model,
        current_id=tree.current_id,
        total_tokens=cur_node.total_tokens,
    )
    return LoadedSession(
        summary=summary,
        tree=tree,
        system_messages=system_messages,
        pending_records=pending,
    )
