"""Human-readable /context inspection view formatting."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from potagent.compaction import (
    DEFAULT_COMPACT_THRESHOLD,
    estimate_message_tokens,
    estimate_messages_tokens,
    extract_compaction_summary,
    is_compaction_summary_message,
)


def _stringify_content(msg: Mapping[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if content is not None:
        return json.dumps(content, ensure_ascii=False)
    return ""


def _format_tool_calls_brief(msg: Mapping[str, Any]) -> str:
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
        return ""
    names: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function")
        if isinstance(fn, Mapping):
            names.append(str(fn.get("name") or "tool"))
        else:
            names.append(str(tc.get("name") or "tool"))
    return ", ".join(names)


def _format_tool_calls_full(msg: Mapping[str, Any]) -> list[str]:
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
        return []
    out: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function")
        if isinstance(fn, Mapping):
            t_name = str(fn.get("name") or "tool")
            t_args = str(fn.get("arguments") or "{}")
        else:
            t_name = str(tc.get("name") or "tool")
            t_args = "{}"
        out.append(f"-> {t_name}({t_args})")
    return out


def _single_line_preview(text: str, max_len: int = 100) -> str:
    collapsed = " ".join(text.split())
    if not collapsed:
        return "(empty)"
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max(1, max_len - 1)] + "…"


def _is_microcompacted_tool(msg: Mapping[str, Any]) -> bool:
    content = msg.get("content")
    return (
        msg.get("role") == "tool"
        and isinstance(content, str)
        and content.startswith("[compacted ")
    )


def _message_role_label(msg: Mapping[str, Any]) -> str:
    if is_compaction_summary_message(msg):
        return "summary"
    role = str(msg.get("role") or "unknown")
    if role == "tool":
        return f"tool:{msg.get('name') or 'tool'}"
    return role


def _format_single_message_full(
    idx: int,
    msg: Mapping[str, Any],
    *,
    role_label: str | None = None,
) -> str:
    lbl = role_label or _message_role_label(msg)
    est = estimate_message_tokens(msg)
    lines = [f"── #{idx} [{lbl}] (~{est:,} tok) ──"]
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        lines.append("[reasoning]")
        lines.append(reasoning.strip())
    tc_lines = _format_tool_calls_full(msg)
    if tc_lines:
        lines.append("[tool_calls]")
        lines.extend(tc_lines)
    content = _stringify_content(msg).strip()
    if content:
        lines.append(content)
    elif not tc_lines and not (isinstance(reasoning, str) and reasoning.strip()):
        lines.append("(empty)")
    return "\n".join(lines)


def _format_message_by_index(
    messages: Sequence[Mapping[str, Any]],
    message_index: int,
    implicit_system_prompt: str | None,
) -> str:
    if message_index == 0:
        if implicit_system_prompt:
            return _format_single_message_full(
                0,
                {"role": "system", "content": implicit_system_prompt},
                role_label="system (implicit)",
            )
        raise IndexError("No implicit system prompt; message indices start at 1.")
    if 1 <= message_index <= len(messages):
        return _format_single_message_full(message_index, messages[message_index - 1])
    if len(messages) == 0:
        raise IndexError("Context has no messages.")
    raise IndexError(
        f"Message #{message_index} out of range (valid: 1..{len(messages)})."
    )


def _build_context_header(
    msg_count: int,
    *,
    total_est: int,
    imp_tokens: int,
    n_ctx: int | None,
    reported_tokens: int,
    auto_compact: bool,
    compact_threshold: float,
    implicit_system_prompt: str | None,
) -> str:
    msg_lbl = "message" if msg_count == 1 else "messages"
    if n_ctx and n_ctx > 0:
        pct = round((total_est / n_ctx) * 100)
        head_parts = [f"Context: {total_est:,} / {n_ctx:,} est. tokens ({pct}%)"]
    else:
        head_parts = [f"Context: {total_est:,} est. tokens"]
    head_parts.append(f"{msg_count} {msg_lbl}")
    if implicit_system_prompt:
        head_parts[1] += f" (+implicit system ~{imp_tokens:,} tok)"
    if reported_tokens > 0:
        head_parts.append(f"last server: {reported_tokens:,} tok")
    ac_txt = f"on @ {round(compact_threshold * 100)}%" if auto_compact else "off"
    head_parts.append(f"auto-compact: {ac_txt}")
    return " • ".join(head_parts)


def _build_context_breakdown(
    messages: Sequence[Mapping[str, Any]],
    *,
    imp_tokens: int,
    implicit_system_prompt: str | None,
) -> str | None:
    counts: dict[str, int] = {}
    toks: dict[str, int] = {}
    micro_tools = 0
    if implicit_system_prompt:
        counts["system"] = 1
        toks["system"] = imp_tokens
    for msg in messages:
        bucket = (
            "summary"
            if is_compaction_summary_message(msg)
            else str(msg.get("role") or "unknown")
        )
        counts[bucket] = counts.get(bucket, 0) + 1
        toks[bucket] = toks.get(bucket, 0) + estimate_message_tokens(msg)
        if _is_microcompacted_tool(msg):
            micro_tools += 1

    known = ("system", "summary", "user", "assistant", "tool")
    bd_parts: list[str] = []
    for bucket in known:
        if counts.get(bucket, 0) <= 0:
            continue
        extra = (
            f", {micro_tools} microcompacted"
            if bucket == "tool" and micro_tools > 0
            else ""
        )
        bd_parts.append(f"{bucket} {counts[bucket]} (~{toks[bucket]:,} tok{extra})")
    for bucket, cnt in counts.items():
        if bucket not in known and cnt > 0:
            bd_parts.append(f"{bucket} {cnt} (~{toks[bucket]:,} tok)")

    return f"Breakdown: {' • '.join(bd_parts)}" if bd_parts else None


def _format_full_context(
    header_lines: list[str],
    messages: Sequence[Mapping[str, Any]],
    implicit_system_prompt: str | None,
) -> str:
    lines = list(header_lines)
    if implicit_system_prompt:
        lines.extend(
            [
                "",
                _format_single_message_full(
                    0,
                    {"role": "system", "content": implicit_system_prompt},
                    role_label="system (implicit)",
                ),
            ]
        )
    if not messages and not implicit_system_prompt:
        lines.extend(["", "(no messages in context)"])
    for idx, msg in enumerate(messages, start=1):
        lines.extend(["", _format_single_message_full(idx, msg)])
    return "\n".join(lines)


def _format_overview_row(
    idx: int,
    msg: Mapping[str, Any],
    *,
    latest_summary_idx: int | None,
) -> str:
    lbl = _message_role_label(msg)
    est = estimate_message_tokens(msg)
    tags: list[str] = []
    if isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"]:
        tags.append("+reasoning")
    if _is_microcompacted_tool(msg):
        tags.append("microcompacted")
    tc_brief = _format_tool_calls_brief(msg)
    if tc_brief:
        tags.append(f"-> {tc_brief}")
    tag_str = f" [{' · '.join(tags)}]" if tags else ""
    if idx == latest_summary_idx:
        preview = "(shown above)"
    else:
        preview = _single_line_preview(_stringify_content(msg), 96)
        if preview == "(empty)" and tc_brief:
            preview = ""
    row = f"#{idx} [{lbl}] (~{est:,} tok){tag_str}"
    return f"{row} {preview}" if preview else row


def _format_overview_context(
    header_lines: list[str],
    messages: Sequence[Mapping[str, Any]],
    *,
    imp_tokens: int,
    implicit_system_prompt: str | None,
) -> str:
    lines = list(header_lines)
    summary = extract_compaction_summary(messages)
    latest_summary_idx: int | None = None
    if summary:
        for idx in range(len(messages), 0, -1):
            if is_compaction_summary_message(messages[idx - 1]):
                latest_summary_idx = idx
                break
        lines.extend(["", "── Compacted Summary ──", summary])

    lines.extend(["", f"── Messages in Context ({len(messages)}) ──"])
    if implicit_system_prompt:
        imp_prev = _single_line_preview(implicit_system_prompt, 96)
        lines.append(f"#0 [system (implicit)] (~{imp_tokens:,} tok) {imp_prev}")
    if not messages:
        lines.append("(no conversation messages yet)")
    for idx, msg in enumerate(messages, start=1):
        lines.append(
            _format_overview_row(idx, msg, latest_summary_idx=latest_summary_idx)
        )

    lines.extend(
        [
            "",
            "Tip: /context <#> for a message • /context full for verbatim dump • "
            "/context summary",
        ]
    )
    return "\n".join(lines)


def format_context_view(
    messages: Sequence[Mapping[str, Any]],
    *,
    mode: Literal["overview", "summary", "full"] = "overview",
    message_index: int | None = None,
    n_ctx: int | None = None,
    reported_tokens: int = 0,
    auto_compact: bool = True,
    compact_threshold: float = DEFAULT_COMPACT_THRESHOLD,
    implicit_system_prompt: str | None = None,
) -> str:
    """Format an inspection view of the current LLM context and compaction state."""
    if mode == "summary":
        summary = extract_compaction_summary(messages)
        return summary if summary else "No compaction summary in current context."

    if message_index is not None:
        return _format_message_by_index(messages, message_index, implicit_system_prompt)

    msg_tokens = estimate_messages_tokens(messages)
    imp_tokens = (
        estimate_message_tokens({"role": "system", "content": implicit_system_prompt})
        if implicit_system_prompt
        else 0
    )
    header = _build_context_header(
        len(messages),
        total_est=msg_tokens + imp_tokens,
        imp_tokens=imp_tokens,
        n_ctx=n_ctx,
        reported_tokens=reported_tokens,
        auto_compact=auto_compact,
        compact_threshold=compact_threshold,
        implicit_system_prompt=implicit_system_prompt,
    )
    header_lines = [header]
    breakdown = _build_context_breakdown(
        messages,
        imp_tokens=imp_tokens,
        implicit_system_prompt=implicit_system_prompt,
    )
    if breakdown:
        header_lines.append(breakdown)

    if mode == "full":
        return _format_full_context(header_lines, messages, implicit_system_prompt)
    return _format_overview_context(
        header_lines,
        messages,
        imp_tokens=imp_tokens,
        implicit_system_prompt=implicit_system_prompt,
    )
