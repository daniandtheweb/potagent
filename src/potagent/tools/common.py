"""Shared limits, path sandbox, truncation, binary, and glob helpers."""

from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import Any

MAX_LINE_CHARS = 2_000
SHELL_MAX_LINES = 400
SHELL_MAX_BYTES = 20_000
DIFF_MAX_LINES = 120
DIFF_MAX_BYTES = 8_000
SEARCH_MAX_BYTES = 16_000
SHELL_STREAM_CAP_BYTES = 512_000
# Far more alternatives than a real "{a,b}" glob needs
MAX_BRACE_PATTERNS = 1_000

DEFAULT_IGNORE_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".tox",
    }
)


def positive_int_arg(args: dict[str, Any], name: str) -> int | None:
    """An optional integer argument that must be 1 or more."""
    raw = args.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def resolve_in_workspace(workspace_root: Path, raw_path: str) -> Path:
    """Resolve raw_path within workspace_root, rejecting paths that escape."""
    resolved = (workspace_root / raw_path).resolve()
    try:
        resolved.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace: {raw_path}") from exc
    return resolved


def clip_line(line: str, limit: int = MAX_LINE_CHARS) -> str:
    """Clip a single long line with an explicit omitted-character marker."""
    if len(line) <= limit:
        return line
    return f"{line[:limit]} ... [truncated {len(line) - limit:,} chars]"


def truncate_head(
    lines: list[str],
    *,
    max_lines: int,
    max_bytes: int,
    max_line_chars: int = MAX_LINE_CHARS,
) -> tuple[list[str], bool, int]:
    """Keep leading whole lines within line/byte limits (clipped per line)."""
    if not lines:
        return [], False, 0

    kept: list[str] = []
    used_bytes = 0
    for idx, raw_line in enumerate(lines):
        if len(kept) >= max_lines:
            return kept, True, len(lines) - idx
        line = clip_line(raw_line, max_line_chars)
        line_bytes = len(line.encode("utf-8")) + (1 if kept else 0)
        if kept and used_bytes + line_bytes > max_bytes:
            return kept, True, len(lines) - idx
        kept.append(line)
        used_bytes += line_bytes
    return kept, False, 0


def truncate_tail(
    text: str,
    *,
    max_lines: int,
    max_bytes: int,
    max_line_chars: int = MAX_LINE_CHARS,
) -> tuple[str, bool, int]:
    """Keep trailing whole lines within line/byte limits (preserving errors at end)."""
    if not text:
        return "", False, 0

    lines = text.rstrip("\r\n").splitlines()
    if not lines:
        return "", False, 0

    kept_rev: list[str] = []
    used_bytes = 0
    for idx in range(len(lines) - 1, -1, -1):
        if len(kept_rev) >= max_lines:
            omitted = len(lines) - len(kept_rev)
            return "\n".join(reversed(kept_rev)), True, omitted
        line = clip_line(lines[idx], max_line_chars)
        line_bytes = len(line.encode("utf-8")) + (1 if kept_rev else 0)
        if kept_rev and used_bytes + line_bytes > max_bytes:
            omitted = len(lines) - len(kept_rev)
            return "\n".join(reversed(kept_rev)), True, omitted
        kept_rev.append(line)
        used_bytes += line_bytes

    return "\n".join(reversed(kept_rev)), False, 0


def is_binary_bytes(sample: bytes) -> bool:
    """Heuristically classify a byte sample as binary rather than UTF-8 text."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True

    # Trim up to 3 trailing bytes in case sample sliced a multi-byte UTF-8 sequence.
    decoded: str | None = None
    for trim in range(4):
        chunk = sample[: len(sample) - trim] if trim else sample
        if not chunk:
            break
        try:
            decoded = chunk.decode("utf-8")
            break
        except UnicodeDecodeError:
            continue

    if decoded is not None:
        if not decoded:
            return False
        ctrl = sum(1 for ch in decoded if ord(ch) < 32 and ch not in "\t\n\r")
        return (ctrl / len(decoded)) > 0.05

    non_text = sum(1 for b in sample if b < 9 or (13 < b < 32) or b == 127 or b >= 128)
    return (non_text / len(sample)) > 0.30


def _translate_glob_segment(seg: str) -> str:
    """Translate one path segment of a glob into a regex that never crosses '/'."""
    out: list[str] = []
    idx = 0
    n = len(seg)
    while idx < n:
        ch = seg[idx]
        idx += 1
        if ch == "*":
            while idx < n and seg[idx] == "*":
                idx += 1
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[":
            end = idx
            if end < n and seg[end] in "!^":
                end += 1
            if end < n and seg[end] == "]":
                end += 1
            while end < n and seg[end] != "]":
                end += 1
            if end >= n:
                out.append(re.escape(ch))
                continue
            body = seg[idx:end]
            idx = end + 1
            negate = body[:1] in ("!", "^")
            if negate:
                body = body[1:]
            body = body.replace("\\", "\\\\").replace("[", "\\[")
            out.append(f"(?!/)[{'^' if negate else ''}{body}]")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def _split_options(group: str) -> list[str]:
    """The options of a brace group's inside, split at its own commas only."""
    options: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(group):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            options.append(group[start:idx])
            start = idx + 1
    options.append(group[start:])
    return options


@functools.lru_cache(maxsize=256)
def expand_braces(pattern: str) -> tuple[str, ...]:
    """Every pattern that the "{a,b}" groups in pattern stand for.

    "*.{ts,tsx}" stands for "*.ts" and "*.tsx", and groups can nest. A "{"
    without a matching "}" is an error, as it is for ripgrep, so a pattern
    works the same with or without rg.
    """
    depth = 0
    start = 0
    for idx, ch in enumerate(pattern):
        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                head, tail = pattern[:start], pattern[idx + 1 :]
                expanded = [
                    full
                    for option in _split_options(pattern[start + 1 : idx])
                    for full in expand_braces(head + option + tail)
                ]
                # Stops a pattern like "{a,b}{a,b}..." from blowing up
                if len(expanded) > MAX_BRACE_PATTERNS:
                    raise ValueError(
                        f"Glob {pattern!r} has too many {{a,b}} combinations"
                    )
                return tuple(expanded)
    if depth:
        raise ValueError(f"Glob {pattern!r} has a '{{' without a matching '}}'")
    return (pattern,)


@functools.lru_cache(maxsize=256)
def _compile_glob(pat: str, ignore_case: bool) -> re.Pattern[str] | None:
    segments = [seg for seg in pat.split("/") if seg]
    if not segments:
        return None
    if "/" not in pat:
        # A bare filename pattern ("*.py") matches at any depth.
        segments.insert(0, "**")
    elif pat.endswith("/"):
        # "src/" means everything below src.
        segments.append("**")

    parts: list[str] = []
    last = len(segments) - 1
    for idx, seg in enumerate(segments):
        if seg == "**":
            parts.append(".*" if idx == last else "(?:[^/]+/)*")
        else:
            parts.append(_translate_glob_segment(seg) + ("" if idx == last else "/"))
    flags = re.DOTALL | (re.IGNORECASE if ignore_case else 0)
    try:
        return re.compile("".join(parts), flags)
    except re.error:
        return re.compile(re.escape(pat), flags)


def matches_glob(rel_posix: str, pattern: str, *, ignore_case: bool = False) -> bool:
    """Match a workspace-relative POSIX path against a glob pattern.

    "*" and "?" stay within one path segment, "**" spans zero or more
    directories, a pattern without "/" matches the file name at any depth,
    and "{a,b}" matches either option.
    """
    pat = pattern.replace("\\", "/")
    # Drop leading "./" segments and slashes only; a plain lstrip("./") would
    # also eat the dot of dotfile patterns such as ".env*" or ".github/*.yml".
    while pat.startswith("./"):
        pat = pat[2:]
    pat = pat.lstrip("/")
    for option in expand_braces(pat):
        regex = _compile_glob(option, ignore_case)
        if regex is None or regex.fullmatch(rel_posix) is not None:
            return True
    return False
