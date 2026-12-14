"""Web page fetch tool."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from potagent.tools.spec import ToolSpec
from potagent.tools.web.html import html_to_main_text, html_to_text
from potagent.tools.web.http import decode_bytes, http_get, is_text_mime

FETCH_MAX_LINES = 400
FETCH_MAX_BYTES = 20_000
FETCH_MAX_LINE_CHARS = 2_000
FETCH_MAX_MATCHES = 40
# Two lines, since in converted Markdown the nearest neighbour is often blank.
FETCH_MATCH_CONTEXT = 2
CACHE_MAX_PAGES = 8
CACHE_TTL_SECONDS = 900.0


@dataclass(frozen=True, slots=True)
class _Page:
    """A fetched document converted to readable lines."""

    final_url: str
    title: str
    mime: str
    lines: tuple[str, ...]
    trimmed: bool


class PageCache:
    """Small in-memory LRU of converted pages.

    Paginating or searching a page reuses the first download, so follow-up
    calls are instant and line numbers stay stable between them.
    """

    def __init__(
        self,
        *,
        max_pages: int = CACHE_MAX_PAGES,
        ttl: float = CACHE_TTL_SECONDS,
    ) -> None:
        self._max_pages = max_pages
        self._ttl = ttl
        self._lock = threading.Lock()
        self._pages: OrderedDict[tuple[str, bool], tuple[float, _Page]] = OrderedDict()

    def get(self, url: str, full_page: bool) -> _Page | None:
        key = (url, full_page)
        with self._lock:
            hit = self._pages.get(key)
            if hit is None:
                return None
            stored_at, page = hit
            if time.monotonic() - stored_at > self._ttl:
                del self._pages[key]
                return None
            self._pages.move_to_end(key)
            return page

    def put(self, url: str, full_page: bool, page: _Page) -> None:
        now = time.monotonic()
        with self._lock:
            # Also index by the post-redirect URL, which pagination hints use.
            for key_url in {url, page.final_url}:
                self._pages[(key_url, full_page)] = (now, page)
                self._pages.move_to_end((key_url, full_page))
            while len(self._pages) > self._max_pages:
                self._pages.popitem(last=False)


def _clip_line(line: str) -> str:
    if len(line) > FETCH_MAX_LINE_CHARS:
        return line[:FETCH_MAX_LINE_CHARS] + " ... [line truncated]"
    return line


def _truncate_lines(
    lines: tuple[str, ...],
    *,
    start_line: int,
    end_line: int | None,
) -> tuple[list[str], int, bool]:
    """Return (selected_lines, last_line_number, truncated) within the budgets."""
    total = len(lines)
    stop = min(end_line, total) if end_line is not None else total
    selected: list[str] = []
    byte_count = 0
    truncated = stop < total
    last_line = start_line - 1

    for idx in range(start_line - 1, stop):
        raw_line = _clip_line(lines[idx])
        line_bytes = len(raw_line.encode("utf-8")) + 1
        if len(selected) >= FETCH_MAX_LINES or (
            selected and byte_count + line_bytes > FETCH_MAX_BYTES
        ):
            truncated = True
            break
        selected.append(raw_line)
        byte_count += line_bytes
        last_line = idx + 1

    return selected, last_line, truncated


def _decode_body(
    decoded: str, *, mime: str, final_url: str, full_page: bool
) -> tuple[str, str, bool]:
    """Return (title, readable_text, trimmed) for a decoded response body."""
    head_sample = decoded[:512].lstrip().lower()
    is_html = mime in ("text/html", "application/xhtml+xml") or (
        not mime
        and (head_sample.startswith("<!doctype html") or "<html" in head_sample)
    )
    if is_html:
        if full_page:
            title, text = html_to_text(decoded, base_url=final_url)
            return title, text, False
        return html_to_main_text(decoded, base_url=final_url)
    if mime == "application/json" or mime.endswith("+json"):
        try:
            pretty = json.dumps(json.loads(decoded), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            return "", decoded, False
        return "", pretty, False
    return "", decoded, False


def _load_page(
    url: str, *, full_page: bool, timeout: float, cache: PageCache | None
) -> _Page:
    key_url = url.strip()
    if cache is not None and (cached := cache.get(key_url, full_page)) is not None:
        return cached

    final_url, content_type, data = http_get(
        url,
        timeout=timeout,
        accept="text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.1",
    )
    mime = content_type.split(";", 1)[0].strip().lower()
    if not is_text_mime(content_type, data):
        raise ValueError(f"Unsupported binary content type: {mime or 'binary'}")

    decoded = decode_bytes(data, content_type)
    title, body, trimmed = _decode_body(
        decoded, mime=mime, final_url=final_url, full_page=full_page
    )
    page = _Page(
        final_url=final_url,
        title=title,
        mime=mime,
        lines=tuple(body.splitlines()),
        trimmed=trimmed,
    )
    if cache is not None:
        cache.put(key_url, full_page, page)
    return page


def _compile_pattern(pattern: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return re.compile(re.escape(pattern), re.IGNORECASE)


def _format_matches(
    page: _Page, pattern: str, *, start_line: int, end_line: int | None
) -> list[str]:
    """Render lines matching pattern (grep style, with context) plus a footer."""
    total = len(page.lines)
    stop = min(end_line, total) if end_line is not None else total
    regex = _compile_pattern(pattern)
    hits = [idx for idx in range(start_line - 1, stop) if regex.search(page.lines[idx])]
    scope = f"lines {start_line}-{stop} of {total}"
    if not hits:
        return [f"(no lines match {pattern!r} in {scope})"]

    hit_set = set(hits)
    out: list[str] = []
    shown = 0
    byte_count = 0
    prev_idx: int | None = None
    for hit in hits:
        if shown >= FETCH_MAX_MATCHES or byte_count > FETCH_MAX_BYTES:
            break
        lo = max(start_line - 1, hit - FETCH_MATCH_CONTEXT)
        hi = min(stop - 1, hit + FETCH_MATCH_CONTEXT)
        for idx in range(lo, hi + 1):
            if prev_idx is not None and idx <= prev_idx:
                continue
            if prev_idx is not None and idx > prev_idx + 1:
                out.append("--")
            sep = ":" if idx in hit_set else "-"
            row = f"{idx + 1}{sep} {_clip_line(page.lines[idx])}"
            out.append(row)
            byte_count += len(row.encode("utf-8")) + 1
            prev_idx = idx
        shown += 1

    summary = f"{len(hits)} matching lines for {pattern!r} in {scope}"
    if shown < len(hits):
        summary += f" (showing first {shown})"
    hint = f"[read around a match with web_fetch(url={page.final_url!r}, start_line=N)]"
    return [*out, "---", summary, hint]


def web_fetch(
    url: str,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    pattern: str | None = None,
    full_page: bool = False,
    timeout: float = 20.0,
    cache: PageCache | None = None,
) -> str:
    """Fetch a web URL and return line-numbered readable content.

    HTML is reduced to its main content unless full_page is set. With pattern,
    only matching lines (with nearby context) are returned.
    """
    if start_line < 1:
        raise ValueError("start_line must be >= 1")
    if end_line is not None and end_line < start_line:
        raise ValueError("end_line must be >= start_line")

    page = _load_page(url, full_page=full_page, timeout=timeout, cache=cache)
    total = len(page.lines)

    header = [f"URL: {page.final_url}"]
    if page.title:
        header.append(f"Title: {page.title}")
    if page.mime:
        header.append(f"Content-Type: {page.mime}")
    if page.trimmed:
        header.append(
            "Content: main content only "
            "(full_page=true adds navigation, sidebars, and footers)"
        )

    if total == 0:
        return "\n".join([*header, "(empty document)"])
    if start_line > total:
        msg = f"(start_line {start_line} is beyond end of document: {total} lines)"
        return "\n".join([*header, msg])

    if pattern:
        matches = _format_matches(
            page, pattern, start_line=start_line, end_line=end_line
        )
        return "\n".join([*header, "---", *matches])

    selected, last, truncated = _truncate_lines(
        page.lines, start_line=start_line, end_line=end_line
    )
    numbered = [f"{start_line + i}: {line}" for i, line in enumerate(selected)]
    footer = [f"Lines {start_line}-{last} of {total}"]
    if truncated and last < total:
        footer.append(
            f"[truncated; use web_fetch(url={page.final_url!r}, start_line={last + 1})"
            " or pattern=... to search]"
        )
    return "\n".join([*header, "---", *numbered, "---", *footer])


def _run_web_fetch(cache: PageCache, args: dict[str, Any]) -> str:
    url = str(args.get("url") or "")
    raw_start = args.get("start_line")
    raw_end = args.get("end_line")
    raw_full = args.get("full_page")
    return web_fetch(
        url,
        start_line=int(raw_start) if raw_start is not None else 1,
        end_line=int(raw_end) if raw_end is not None else None,
        pattern=str(args.get("pattern") or "") or None,
        full_page=raw_full is True or str(raw_full).strip().lower() == "true",
        cache=cache,
    )


def make_web_fetch_tool() -> ToolSpec:
    """Create the web_fetch tool specification (with its own page cache)."""
    cache = PageCache()
    return ToolSpec(
        name="web_fetch",
        description=(
            "Fetch an http/https webpage, JSON endpoint, or text document "
            "and return line-numbered readable content (main content only "
            "for HTML). Page through long documents with start_line, or pass "
            "pattern to list only the matching lines. Repeat calls on the "
            "same URL are served from a cache."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full http:// or https:// URL to fetch.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based starting line number (default 1).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-based inclusive end line (optional).",
                },
                "pattern": {
                    "type": "string",
                    "description": (
                        "Case-insensitive regex; return only matching lines "
                        "with their line numbers and nearby context lines."
                    ),
                },
                "full_page": {
                    "type": "boolean",
                    "description": (
                        "Include navigation, sidebars, and footers instead of "
                        "only the main content (default false)."
                    ),
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        handler=lambda args: _run_web_fetch(cache, args),
    )
