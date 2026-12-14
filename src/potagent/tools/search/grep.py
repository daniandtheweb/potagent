"""Workspace content search tool (ripgrep with pure-Python fallback)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from potagent.tools.common import (
    DEFAULT_IGNORE_DIRS,
    MAX_LINE_CHARS,
    SEARCH_MAX_BYTES,
    clip_line,
    is_binary_bytes,
    matches_glob,
    resolve_in_workspace,
    truncate_head,
)
from potagent.tools.spec import ToolSpec


def _grep_with_python(
    root: Path,
    target: Path,
    *,
    pattern: str,
    glob_pat: str | None,
    case_sensitive: bool,
    literal: bool,
    max_matches: int,
) -> tuple[list[str], int, bool]:
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(re.escape(pattern) if literal else pattern, flags)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc

    files: list[Path] = []
    if target.is_file():
        files = [target]
    else:
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_IGNORE_DIRS)
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                rel = fp.relative_to(root).as_posix()
                if glob_pat and not matches_glob(rel, glob_pat):
                    continue
                files.append(fp)

    out_lines: list[str] = []
    total_matches = 0
    hit_limit = False

    for fp in files:
        try:
            with fp.open("rb") as fh:
                head = fh.read(8192)
            if is_binary_bytes(head):
                continue
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        rel = fp.relative_to(root).as_posix()
        for line_no, raw_ln in enumerate(text.splitlines(), start=1):
            if regex.search(raw_ln) is not None:
                total_matches += 1
                if len(out_lines) < max_matches:
                    out_lines.append(f"{rel}:{line_no}:{clip_line(raw_ln)}")
                else:
                    hit_limit = True
                    return out_lines, total_matches, hit_limit

    return out_lines, total_matches, hit_limit


def _grep_with_rg(
    root: Path,
    target: Path,
    *,
    pattern: str,
    glob_pat: str | None,
    case_sensitive: bool,
    literal: bool,
    max_matches: int,
) -> tuple[list[str], bool] | None:
    rg_bin = shutil.which("rg")
    if not rg_bin:
        return None

    rel_target = "." if target == root else target.relative_to(root).as_posix()
    cmd = [
        rg_bin,
        "--no-heading",
        "--with-filename",
        "--line-number",
        "--color=never",
        f"--max-columns={MAX_LINE_CHARS}",
        "--max-columns-preview",
    ]
    if literal:
        cmd.append("-F")
    if not case_sensitive:
        cmd.append("-i")
    if glob_pat:
        cmd.extend(["--glob", glob_pat])
    for ignored in sorted(DEFAULT_IGNORE_DIRS):
        cmd.extend(["--glob", f"!{ignored}/"])
    cmd.extend(["--", pattern, rel_target])

    try:
        proc = subprocess.run(
            cmd,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if proc.returncode == 1:
        return [], False
    if proc.returncode not in (0, 1):
        err = (proc.stderr or proc.stdout or "rg search failed").strip()
        raise ValueError(err)

    raw_lines = [ln for ln in proc.stdout.splitlines() if ln]
    norm_lines: list[str] = []
    truncated = len(raw_lines) > max_matches
    for ln in raw_lines[:max_matches]:
        # Normalize "./sub/file.py:12:..." or Windows backslashes before line number.
        parts = ln.split(":", 2)
        if len(parts) == 3:
            p_part = parts[0].replace("\\", "/")
            if p_part.startswith("./"):
                p_part = p_part[2:]
            norm_lines.append(f"{p_part}:{parts[1]}:{clip_line(parts[2])}")
        else:
            norm_lines.append(clip_line(ln))
    return norm_lines, truncated


def _run_grep(root: Path, args: dict[str, Any]) -> str:
    pattern = str(args["pattern"])
    if not pattern:
        raise ValueError("pattern must be non-empty")
    raw_path = str(args.get("path") or ".")
    glob_pat = str(args["glob"]).strip() if args.get("glob") else None
    case_sensitive = bool(args.get("case_sensitive", True))
    literal = bool(args.get("literal", False))
    max_matches = min(max(1, int(args.get("max_matches") or 100)), 500)
    target = resolve_in_workspace(root, raw_path)
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {raw_path}")

    rg_res = _grep_with_rg(
        root,
        target,
        pattern=pattern,
        glob_pat=glob_pat,
        case_sensitive=case_sensitive,
        literal=literal,
        max_matches=max_matches,
    )
    if rg_res is not None:
        lines, hit_max = rg_res
    else:
        lines, _total, hit_max = _grep_with_python(
            root,
            target,
            pattern=pattern,
            glob_pat=glob_pat,
            case_sensitive=case_sensitive,
            literal=literal,
            max_matches=max_matches,
        )

    if not lines:
        return "(no matches)"
    kept, byte_trunc, _om = truncate_head(
        lines,
        max_lines=max_matches,
        max_bytes=SEARCH_MAX_BYTES,
    )
    if hit_max or byte_trunc:
        kept.append(
            f"... [truncated at {len(kept)} matches; refine path, glob, "
            "or pattern to narrow results]"
        )
    return "\n".join(kept)


def make_grep_tool(root: Path) -> ToolSpec:
    """Create the workspace-scoped grep tool specification."""
    return ToolSpec(
        name="grep",
        description=(
            "Search file contents for a regex or literal pattern, returning "
            "'path:line: text' matches while skipping binaries and ignored dirs."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex pattern (or literal when literal=true).",
                },
                "path": {
                    "type": "string",
                    "description": "File or directory inside workspace (default '.').",
                },
                "glob": {
                    "type": "string",
                    "description": "Optional filename filter (e.g. '*.py').",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Case-sensitive match (default true).",
                },
                "literal": {
                    "type": "boolean",
                    "description": "Treat pattern as plain text (default false).",
                },
                "max_matches": {
                    "type": "integer",
                    "description": "Maximum matches to return (default 100).",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_grep(root, args),
    )
