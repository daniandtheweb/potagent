"""Web page fetch tool."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from potagent.tools.spec import ToolSpec
from potagent.tools.web.html import embedded_data, html_to_main_text
from potagent.tools.web.http import (
    MAX_DOWNLOAD_BYTES,
    decode_bytes,
    http_get,
    is_text_mime,
)

# The same size as a read_file page; the rest is in the saved file
MAX_BYTES = 50 * 1024
# Minified scripts and data URIs can make a single line enormous
MAX_LINE_CHARS = 2_000
DATA_NOTICE = (
    "[The page has no readable text without JavaScript; this is the description "
    "and data embedded in its HTML.]"
)
NO_TEXT_NOTICE = (
    "[No readable text: the page may need JavaScript, or the site blocks "
    "automated access. Look for another source.]"
)
GITHUB_BLOB_RE = re.compile(r"^https?://github\.com/([^/]+)/([^/]+)/blob/(.+)$")


def _request_url(url: str) -> str:
    """The URL to download: no fragment, and GitHub files as raw text."""
    url = url.strip().split("#", 1)[0]
    if match := GITHUB_BLOB_RE.match(url):
        owner, repo, rest = match.groups()
        return f"https://raw.githubusercontent.com/{owner}/{repo}/{rest}"
    return url


def _readable(decoded: str, mime: str, final_url: str) -> tuple[str, str, str]:
    """The title, the readable text, and a notice about how it was found."""
    sample = decoded[:512].lstrip().lower()
    if mime in ("text/html", "application/xhtml+xml") or (
        not mime and (sample.startswith("<!doctype html") or "<html" in sample)
    ):
        title, text, _trimmed = html_to_main_text(decoded, base_url=final_url)
        if text.strip():
            return title, text, ""
        if data := embedded_data(decoded):
            return title, data, DATA_NOTICE
        return title, "", NO_TEXT_NOTICE
    if mime == "application/json" or mime.endswith("+json"):
        try:
            pretty = json.dumps(json.loads(decoded), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
        else:
            return "", pretty, ""
    return "", decoded, ""


def _split_lines(text: str) -> list[str]:
    """The text's lines, split on "\n" only, as read_file and grep do."""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _first_page(lines: list[str]) -> tuple[list[str], bool]:
    """The numbered lines that fit in one page, and whether that is all of them."""
    page: list[str] = []
    size = 0
    whole = True
    for number, line in enumerate(lines, start=1):
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + " ... [line cut]"
            whole = False
        shown = f"{number}: {line}"
        shown_bytes = len(shown.encode("utf-8")) + 1
        if page and size + shown_bytes > MAX_BYTES:
            return page, False
        page.append(shown)
        size += shown_bytes
    return page, whole


def _save(text: str) -> Path:
    """Keep the whole page in a temp file, for read_file and grep."""
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", prefix="potagent-web-", suffix=".md", delete=False
    ) as fh:
        fh.write(text)
    return Path(fh.name)


def web_fetch(url: str, *, timeout: float = 20.0) -> str:
    """A web page as numbered lines of Markdown; a long one is saved to a file."""
    final_url, content_type, data = http_get(
        _request_url(url),
        timeout=timeout,
        accept="text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.1",
    )
    mime = content_type.split(";", 1)[0].strip().lower()
    if not is_text_mime(content_type, data):
        raise ValueError(f"Cannot read {final_url}: it is {mime or 'binary data'}")
    title, text, notice = _readable(decode_bytes(data, content_type), mime, final_url)
    text = text.strip()

    out = [f"URL: {final_url}"]
    if title:
        out.append(f"Title: {title}")
    if len(data) >= MAX_DOWNLOAD_BYTES:
        out.append(
            f"[Only the first {MAX_DOWNLOAD_BYTES // 1_000_000} MB of the page "
            "was downloaded.]"
        )
    if notice:
        out.append(notice)
    lines = _split_lines(text)
    if not lines:
        if not notice:
            out.append("(empty document)")
        return "\n".join(out)

    page, whole = _first_page(lines)
    out.extend(page)
    if not whole:
        path = _save("\n".join(lines) + "\n")
        # No period after the path, so it can't be copied as part of it
        out.append(f"[Showing lines 1-{len(page)} of {len(lines)}. Full page: {path}]")
    return "\n".join(out)


def _run_web_fetch(args: dict[str, Any]) -> str:
    return web_fetch(str(args["url"]))


def make_web_fetch_tool() -> ToolSpec:
    """Create the web_fetch tool specification."""
    return ToolSpec(
        name="web_fetch",
        description=(
            "Fetch an http or https URL and return it as numbered lines: HTML is "
            "converted to Markdown with only the main content, JSON is "
            f"pretty-printed. Up to {MAX_BYTES // 1024} KB is shown; a longer page is "
            "saved whole to the file named at the end, which read_file (with "
            "offset) and grep can read."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The http:// or https:// URL to fetch.",
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        handler=_run_web_fetch,
    )
