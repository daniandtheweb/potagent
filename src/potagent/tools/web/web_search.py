"""Public web search tool."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

from potagent.tools.spec import ToolSpec
from potagent.tools.web.http import BROWSER_USER_AGENT, decode_bytes, http_get

_CHALLENGE_MARKERS = (
    "anomaly-modal",
    "bots use duckduckgo",
    "g-recaptcha",
    "h-captcha",
    "cf-turnstile",
    "challenge-form",
    "verify you are human",
    "complete the following challenge",
)


def _unwrap_ddg_href(href: str) -> str:
    cleaned = html.unescape(href.strip())
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    elif cleaned.startswith("/"):
        cleaned = urljoin("https://html.duckduckgo.com", cleaned)
    parsed = urlsplit(cleaned)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            # parse_qs already percent-decodes; decoding again would corrupt
            # escapes that belong to the target URL (e.g. "%20", "%25").
            return uddg[0]
    return cleaned


class _DDGResultsParser(HTMLParser):
    """Parse search results from DuckDuckGo's non-JS HTML endpoint."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        if tag == "a" and "result__a" in classes:
            href = _unwrap_ddg_href(attr_map.get("href", ""))
            if "ad_provider=" in href or "duckduckgo.com/y.js" in href:
                self._current = None
                return
            self._current = {"title": "", "url": href, "snippet": ""}
            self._capture = "title"
            self._buf.clear()
        elif "result__snippet" in classes and self._current is not None:
            self._capture = "snippet"
            self._buf.clear()

    def handle_endtag(self, tag: str) -> None:
        if self._capture == "title" and tag == "a":
            if self._current is not None:
                self._current["title"] = re.sub(r"\s+", " ", "".join(self._buf)).strip()
                if self._current["url"]:
                    self.results.append(self._current)
            self._capture = None
            self._buf.clear()
        elif self._capture == "snippet" and tag in ("a", "div", "span"):
            if self._current is not None:
                self._current["snippet"] = re.sub(
                    r"\s+", " ", "".join(self._buf)
                ).strip()
            self._capture = None
            self._buf.clear()

    def handle_data(self, data: str) -> None:
        if self._capture is not None:
            self._buf.append(data)


def parse_ddg_html(raw_html: str, *, max_results: int = 8) -> list[dict[str, str]]:
    """Extract search results from DuckDuckGo HTML markup."""
    parser = _DDGResultsParser()
    parser.feed(raw_html)
    parser.close()
    return parser.results[:max_results]


def _looks_like_bot_challenge(raw_html: str) -> bool:
    lower = raw_html.lower()
    return any(marker in lower for marker in _CHALLENGE_MARKERS)


def _format_search_results(query: str, results: list[dict[str, str]]) -> str:
    if not results:
        return f"No web results found for: {query}"
    lines = [f"Search results for: {query}"]
    for i, item in enumerate(results, start=1):
        title = item.get("title") or "(untitled)"
        url = item.get("url") or ""
        snippet = item.get("snippet") or ""
        lines.append(f"{i}. {title}")
        if url:
            lines.append(f"   {url}")
        if snippet:
            lines.append(f"   {snippet}")
    return "\n".join(lines)


def _search_ddg(
    query: str,
    *,
    limit: int,
    timeout: float,
) -> list[dict[str, str]]:
    ddg_url = f"https://html.duckduckgo.com/html/?{urlencode({'q': query})}"
    # Disguise the request as a regular browser: DuckDuckGo's HTML endpoint
    # refuses (CAPTCHA challenge) requests that don't look like one. Send a
    # browser User-Agent plus the navigation headers a real top-level visit
    # would carry.
    _final_url, ct, raw = http_get(
        ddg_url,
        timeout=timeout,
        accept="text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        user_agent=BROWSER_USER_AGENT,
        extra_headers={
            "Accept-Language": "en-US,en;q=0.9",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Upgrade-Insecure-Requests": "1",
        },
    )
    html_text = decode_bytes(raw, ct)
    results = parse_ddg_html(html_text, max_results=limit)
    if not results and _looks_like_bot_challenge(html_text):
        raise ValueError(
            "DuckDuckGo returned a bot/CAPTCHA challenge. Retry later or call "
            "web_fetch with a known URL directly."
        )
    return results


def web_search(
    query: str,
    *,
    max_results: int = 8,
    timeout: float = 15.0,
) -> str:
    """Search the web via DuckDuckGo HTML."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("query must not be empty")
    limit = max(1, min(int(max_results), 20))

    results = _search_ddg(cleaned_query, limit=limit, timeout=timeout)
    return _format_search_results(cleaned_query, results)


def _run_web_search(args: dict[str, Any]) -> str:
    query = str(args.get("query") or "")
    raw_max = args.get("max_results")
    max_results = int(raw_max) if raw_max is not None else 8
    return web_search(
        query,
        max_results=max_results,
    )


def make_web_search_tool() -> ToolSpec:
    """Create the web_search tool specification."""
    return ToolSpec(
        name="web_search",
        description=(
            "Search the public web without API keys (DuckDuckGo HTML) and "
            "return result titles, URLs, and snippets."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query string.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum results to return (1-20, default 8).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_run_web_search,
    )
