"""Offline tests for potagent.tools.web (HTML conversion, web_fetch, web_search)."""

from __future__ import annotations

import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from potagent.tools.registry import build_default_registry
from potagent.tools.web.html import html_to_main_text, html_to_text
from potagent.tools.web.http import _gunzip_capped
from potagent.tools.web.web_fetch import PageCache, web_fetch
from potagent.tools.web.web_search import parse_ddg_html, web_search

_ARTICLE_HTML = (
    "<html><head><title>Guide</title></head><body>"
    '<nav><a href="/home">Home</a> <a href="/pricing">Pricing</a></nav>'
    "<main><h1>Install guide</h1>"
    + "".join(f"<p>Step {i}: run the installer command.</p>" for i in range(1, 31))
    + "<p>Finally, restart the daemon.</p></main>"
    "<aside>Related posts</aside><footer>Copyright Example</footer>"
    "</body></html>"
)


class _FixtureHandler(BaseHTTPRequestHandler):
    hits: dict[str, int] = {}  # noqa: RUF012 - per-path request counter

    def do_GET(self) -> None:
        self.hits[self.path] = self.hits.get(self.path, 0) + 1
        if self.path == "/article.html":
            body = _ARTICLE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/gzip.html":
            html_body = (
                b"<!doctype html><html><head><title>Gzip Page</title>"
                b"<style>body{color:red}</style></head><body>"
                b"<h1>Hello Web</h1>"
                b'<p>Read <a href="/docs/intro">the guide</a>.</p>'
                b"<script>console.log('ignored')</script>"
                b"</body></html>"
            )
            gz = gzip.compress(html_body)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(gz)))
            self.end_headers()
            self.wfile.write(gz)
            return

        if self.path == "/data.json":
            payload = json.dumps({"name": "potagent", "ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/long.txt":
            body = "\n".join(f"line-{i}" for i in range(1, 451)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/binary.png":
            blob = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass


def test_html_to_text_preserves_structure_and_resolves_links() -> None:
    raw = (
        "<html><head><title>Docs Title</title>"
        "<script>secret()</script><style>.hide{display:none}</style></head>"
        "<body><h1>Main Heading</h1>"
        '<p>Check <a href="/ref/api">API docs</a> now.</p>'
        "<ul><li>First item</li><li>Second item</li></ul>"
        "<pre>def hello():\n    return 42</pre>"
        "</body></html>"
    )
    title, text = html_to_text(raw, base_url="https://example.com/home/")
    assert title == "Docs Title"
    assert "secret()" not in text
    assert "display:none" not in text
    assert "# Main Heading" in text
    assert "[API docs](https://example.com/ref/api)" in text
    assert "- First item" in text
    assert "- Second item" in text
    assert "def hello():\n    return 42" in text


def test_html_to_text_handles_lists_tables_blocks_and_edge_links() -> None:
    raw = (
        "<html><body>"
        "<h2>Section</h2>"
        "<p>Line 1<br>Line 2</p>"
        "<hr>"
        "<blockquote>Quoted text</blockquote>"
        "<ol><li>One<ul><li>Nested</li></ul></li><li>Two</li></ol>"
        "<table><tr><th>Col A</th><th>Col B</th></tr>"
        "<tr><td>Val 1</td><td>Val 2</td></tr></table>"
        '<a href="#local">Skip Anchor</a> '
        '<a href="javascript:void(0)">Skip JS</a> '
        '<a href="/empty"></a> '
        '<a href="https://same.example">https://same.example</a>'
        "</body></html>"
    )
    _title, text = html_to_text(raw, base_url="https://example.com/base/")
    assert "## Section" in text
    assert "Line 1\nLine 2" in text
    assert "---" in text
    assert "Quoted text" in text
    assert "1. One" in text
    assert "  - Nested" in text
    assert "2. Two" in text
    assert "Col A | Col B" in text
    assert "Val 1 | Val 2" in text
    assert "[Skip Anchor]" not in text
    assert "Skip Anchor" in text
    assert "[Skip JS]" not in text
    assert "Skip JS" in text
    assert "https://example.com/empty" in text
    assert "[https://same.example]" not in text
    assert "https://same.example" in text


def test_web_fetch_html_gzip_json_pagination_and_errors() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FixtureHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        html_out = web_fetch(f"{base}/gzip.html")
        assert "Title: Gzip Page" in html_out
        assert "# Hello Web" in html_out
        assert f"[the guide]({base}/docs/intro)" in html_out
        assert "ignored" not in html_out

        json_out = web_fetch(f"{base}/data.json")
        assert '"name": "potagent"' in json_out
        assert '"ok": true' in json_out

        page1 = web_fetch(f"{base}/long.txt")
        assert "1: line-1" in page1
        assert "400: line-400" in page1
        assert "401: line-401" not in page1
        assert "start_line=401" in page1

        page2 = web_fetch(f"{base}/long.txt", start_line=401)
        assert "401: line-401" in page2
        assert "450: line-450" in page2
        assert "[truncated;" not in page2

        with pytest.raises(ValueError, match="binary"):
            web_fetch(f"{base}/binary.png")

        with pytest.raises(ValueError, match="http://"):
            web_fetch("file:///etc/passwd")
    finally:
        server.shutdown()
        server.server_close()


def test_web_search_ddg_parser_and_captcha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ddg_html = (
        '<div class="results">'
        '<div class="result"><a class="result__a" '
        'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&amp;rut=1">'
        "Result A</a>"
        '<a class="result__snippet">Snippet for A.</a></div>'
        '<div class="result"><a class="result__a" '
        'href="https://duckduckgo.com/y.js?ad_provider=bing">Ad</a></div>'
        '<div class="result"><a class="result__a" href="https://example.org/b">'
        "Result B</a>"
        '<div class="result__snippet">Snippet for B.</div></div>'
        "</div>"
    )
    parsed = parse_ddg_html(ddg_html, max_results=5)
    assert parsed == [
        {
            "title": "Result A",
            "url": "https://example.com/a",
            "snippet": "Snippet for A.",
        },
        {
            "title": "Result B",
            "url": "https://example.org/b",
            "snippet": "Snippet for B.",
        },
    ]

    def _fake_challenge(
        url: str,
        *,
        timeout: float,
        accept: str,
        max_bytes: int = 2_000_000,
        **_kwargs: Any,
    ) -> tuple[str, str, bytes]:
        body = (
            b"<html><body><div class='anomaly-modal'>"
            b"Unfortunately, bots use DuckDuckGo too.</div></body></html>"
        )
        return url, "text/html", body

    monkeypatch.setattr("potagent.tools.web.web_search.http_get", _fake_challenge)
    with pytest.raises(ValueError, match="CAPTCHA"):
        web_search("potagent")


def test_web_search_ddg_request_is_disguised_as_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from potagent import __version__
    from potagent.tools.web import http as http_mod
    from potagent.tools.web.web_search import BROWSER_USER_AGENT

    captured: dict[str, Any] = {}

    def _fake_http_get(url: str, **kwargs: Any) -> tuple[str, str, bytes]:
        captured["url"] = url
        captured.update(kwargs)
        return url, "text/html", b"<html></html>"

    monkeypatch.setattr("potagent.tools.web.web_search.http_get", _fake_http_get)
    web_search("potagent")

    assert captured["user_agent"] == BROWSER_USER_AGENT
    assert "Chrome" in BROWSER_USER_AGENT
    assert "Potagent" not in BROWSER_USER_AGENT
    assert captured["extra_headers"] == {
        "Accept-Language": "en-US,en;q=0.9",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
    }
    # The default transport still identifies Potagent for web_fetch callers.
    assert f"Potagent/{__version__}" in http_mod.DEFAULT_USER_AGENT


def test_web_tools_forward_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_calls: list[dict[str, Any]] = []
    fetch_calls: list[dict[str, Any]] = []

    def _fake_search(query: str, *, max_results: int = 8) -> str:
        search_calls.append({"query": query, "max_results": max_results})
        return "search-result"

    def _fake_fetch(
        url: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
        pattern: str | None = None,
        full_page: bool = False,
        cache: PageCache | None = None,
    ) -> str:
        assert isinstance(cache, PageCache)
        fetch_calls.append(
            {
                "url": url,
                "start_line": start_line,
                "end_line": end_line,
                "pattern": pattern,
                "full_page": full_page,
            }
        )
        return "fetch-result"

    monkeypatch.setattr(
        "potagent.tools.web.web_search.web_search",
        _fake_search,
    )
    monkeypatch.setattr(
        "potagent.tools.web.web_fetch.web_fetch",
        _fake_fetch,
    )

    reg = build_default_registry(tmp_path)

    s_res = reg.execute(
        "web_search",
        json.dumps({"query": "potagent", "max_results": 5}),
    )
    assert not s_res.is_error
    assert s_res.output == "search-result"
    assert search_calls == [
        {
            "query": "potagent",
            "max_results": 5,
        }
    ]

    f_res = reg.execute(
        "web_fetch",
        json.dumps({"url": "https://example.com", "start_line": 10, "end_line": 20}),
    )
    assert not f_res.is_error
    assert f_res.output == "fetch-result"
    reg.execute(
        "web_fetch",
        json.dumps({"url": "https://example.com", "pattern": "api", "full_page": True}),
    )
    assert fetch_calls == [
        {
            "url": "https://example.com",
            "start_line": 10,
            "end_line": 20,
            "pattern": None,
            "full_page": False,
        },
        {
            "url": "https://example.com",
            "start_line": 1,
            "end_line": None,
            "pattern": "api",
            "full_page": True,
        },
    ]


def test_ddg_redirect_url_is_decoded_exactly_once() -> None:
    from urllib.parse import quote

    from potagent.tools.web.web_search import _unwrap_ddg_href

    for target in (
        "https://x.com/a%20b?q=100%25&r=http%3A%2F%2Fy",
        "https://example.com/plain",
        "https://example.com/wiki/C%2B%2B",
    ):
        href = f"//duckduckgo.com/l/?uddg={quote(target, safe='')}&rut=1"
        assert _unwrap_ddg_href(href) == target
        # The same link as it appears HTML-escaped inside an attribute.
        assert _unwrap_ddg_href(href.replace("&", "&amp;")) == target


def test_html_to_text_handles_omitted_head_close_and_unclosed_links() -> None:
    from potagent.tools.web.html import html_to_text

    # </head> (and even <body>) may legally be omitted.
    title, text = html_to_text(
        "<html><head><title>T</title><meta charset=utf-8>"
        "<style>p{}</style><body><p>Hello body</p></body></html>"
    )
    assert title == "T"
    assert text == "Hello body"
    title, text = html_to_text("<head><title>T</title><link rel=x><h1>Top</h1><p>x")
    assert (title, text) == ("T", "# Top\n\nx")

    # Bare text directly after head content also ends the head.
    title, text = html_to_text("<head><title>T</title>\n  <meta name=a>\nJust text")
    assert (title, text) == ("T", "Just text")

    # Head content is still skipped when the head is closed normally.
    _title, text = html_to_text(
        "<head><title>T</title><script>var a;</script></head><body>ok</body>"
    )
    assert text == "ok"

    # An <a> left open is closed by the next one instead of losing its text.
    _title, text = html_to_text(
        '<p><a href="http://a">first <a href="http://b">second</a> tail</p>'
    )
    assert text == "[first](http://a)[second](http://b) tail"


def test_gunzip_is_capped_and_tolerates_truncated_streams() -> None:
    # A decompression bomb is cut at the cap instead of filling memory.
    bomb = gzip.compress(b"a" * 5_000_000)
    assert _gunzip_capped(bomb, 1000) == b"a" * 1000

    # A stream cut short by the download limit still yields its readable start.
    payload = "".join(f"line {i}\n" for i in range(20_000)).encode()
    partial = _gunzip_capped(gzip.compress(payload)[:2000], 2_000_000)
    assert partial.startswith(b"line 0\nline 1\n")
    assert payload.startswith(partial)

    # A mislabelled, non-gzip body is passed through untouched.
    assert _gunzip_capped(b"plain text", 1000) == b"plain text"


def test_html_to_main_text_keeps_main_content_and_falls_back() -> None:
    title, text, trimmed = html_to_main_text(_ARTICLE_HTML, base_url="https://e.com/")
    assert title == "Guide"
    assert trimmed is True
    assert text.startswith("# Install guide")
    assert "Finally, restart the daemon." in text
    for chrome in ("Pricing", "Related posts", "Copyright Example"):
        assert chrome not in text
        assert chrome in html_to_text(_ARTICLE_HTML)[1]

    # Without <main>, <article> elements are the main content.
    filler = "Long paragraph of article body text. " * 10
    articles = (
        "<body><div>Cookie banner</div>"
        f"<article><h2>One</h2><p>{filler}</p></article>"
        f"<article><h2>Two</h2><p>{filler}</p><button>Share</button></article>"
        "</body>"
    )
    _title, text, trimmed = html_to_main_text(articles)
    assert trimmed is True
    assert "## One" in text and "## Two" in text
    assert "Cookie banner" not in text and "Share" not in text

    # No landmarks at all: only page chrome is stripped.
    plain = f"<body><nav>Menu</nav><div><p>{filler}</p></div></body>"
    _title, text, trimmed = html_to_main_text(plain)
    assert trimmed is True
    assert "Menu" not in text and "Long paragraph" in text

    # A near-empty <main> (script-rendered or mis-tagged page) is distrusted
    # and the rest of the page is returned instead.
    shell = f"<body><main><p>Loading</p></main><div><p>{filler}</p></div></body>"
    _title, text, _trimmed = html_to_main_text(shell)
    assert "Long paragraph" in text

    # Pages too short to be worth trimming come back whole and unflagged.
    _title, text, trimmed = html_to_main_text("<nav>Menu</nav><main>Hi</main>")
    assert (text, trimmed) == ("Menu\nHi", False)

    # Nothing to trim reports trimmed=False.
    assert html_to_main_text("<p>Just a paragraph.</p>") == (
        "",
        "Just a paragraph.",
        False,
    )


def test_web_fetch_main_content_cache_and_pattern_search() -> None:
    _FixtureHandler.hits.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FixtureHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        cache = PageCache()

        main_out = web_fetch(f"{base}/article.html", cache=cache)
        assert "Content: main content only" in main_out
        assert "1: # Install guide" in main_out
        assert "Pricing" not in main_out and "Copyright Example" not in main_out

        full_out = web_fetch(f"{base}/article.html", full_page=True, cache=cache)
        assert "Content: main content only" not in full_out
        assert "Pricing" in full_out and "Copyright Example" in full_out

        # Pagination and searching reuse the cached page: one download per
        # (url, full_page) variant, no matter how many follow-up calls.
        web_fetch(f"{base}/article.html", start_line=5, cache=cache)
        found = web_fetch(f"{base}/article.html", pattern="RESTART", cache=cache)
        assert _FixtureHandler.hits["/article.html"] == 2
        assert "63: Finally, restart the daemon." in found
        assert "61- Step 30: run the installer command." in found
        assert "1 matching lines for 'RESTART' in lines 1-63 of 63" in found
        assert "start_line=N" in found

        # Without a cache every call downloads again.
        web_fetch(f"{base}/article.html")
        assert _FixtureHandler.hits["/article.html"] == 3

        # Matches are capped, grouped with "--", and limited to the line range.
        many = web_fetch(f"{base}/long.txt", pattern=r"line-\d*5$", cache=cache)
        assert "5: line-5" in many and "4- line-4" in many and "--" in many
        assert "45 matching lines" in many and "(showing first 40)" in many
        ranged = web_fetch(
            f"{base}/long.txt", pattern="line-1", start_line=100, end_line=101
        )
        assert "100: line-100" in ranged and "101: line-101" in ranged
        assert "2 matching lines for 'line-1' in lines 100-101 of 450" in ranged

        # An invalid regex is searched literally; no match is reported plainly.
        none = web_fetch(f"{base}/long.txt", pattern="line-(", cache=cache)
        assert "(no lines match 'line-(' in lines 1-450 of 450)" in none
        assert _FixtureHandler.hits["/long.txt"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_page_cache_expires_and_evicts_oldest() -> None:
    from potagent.tools.web.web_fetch import _Page

    def page(url: str) -> _Page:
        return _Page(final_url=url, title="", mime="", lines=("x",), trimmed=False)

    cache = PageCache(max_pages=2, ttl=60.0)
    cache.put("http://a", False, page("http://a"))
    cache.put("http://b", False, page("http://b"))
    assert cache.get("http://a", False) is not None
    cache.put("http://c", False, page("http://c"))
    # "b" was least recently used; full_page variants are separate entries.
    assert cache.get("http://b", False) is None
    assert cache.get("http://a", False) is not None
    assert cache.get("http://a", True) is None

    # A redirected page is also reachable by its final URL.
    cache.put("http://short", False, page("http://long"))
    assert cache.get("http://long", False) is not None

    expired = PageCache(ttl=-1.0)
    expired.put("http://a", False, page("http://a"))
    assert expired.get("http://a", False) is None


def test_html_to_text_formats_inline_code_and_fence_languages() -> None:
    def conv(raw: str) -> str:
        return html_to_text(raw, base_url="https://e.com/")[1]

    # Inline code, keyboard input, and sample output become code spans.
    assert conv("<p>Run <code>pip install x</code>, press <kbd>Ctrl+C</kbd>.</p>") == (
        "Run `pip install x`, press `Ctrl+C`."
    )
    # Markup inside the span is dropped, whitespace collapsed, empties ignored.
    highlighted = '<code><span class="n">os</span>.<a href="/p">path</a>\n .join</code>'
    assert conv(highlighted) == "`os.path .join`"
    assert conv("a<code> </code>b<samp></samp>c") == "abc"
    # Code spans work as link labels and inside list items.
    assert conv('<ul><li><a href="/api"><code>fetch()</code></a> call</li></ul>') == (
        "- [`fetch()`](https://e.com/api) call"
    )
    # Backticks inside the code widen the delimiter (and pad when at an edge).
    assert conv("<code>a `b` c</code>") == "``a `b` c``"
    assert conv("<code>`x`</code>") == "`` `x` ``"
    # An unclosed <code> ends at the next block instead of swallowing the page.
    assert conv("<p>Use <code>foo</p><p>Next paragraph</p>") == (
        "Use `foo`\n\nNext paragraph"
    )
    assert conv("<p>tail <code>open") == "tail `open`"

    # Fenced blocks: no backticks added inside, language taken from the class.
    assert conv('<pre><code class="hljs language-python">x = 1\n</code></pre>') == (
        "```python\nx = 1\n```"
    )
    assert conv('<pre class="lang-sh">\nls -la</pre>') == "```sh\nls -la\n```"
    assert conv("<pre><code>plain <b>bold</b></code></pre>") == ("```\nplain bold\n```")
    assert conv("<pre></pre><p>after</p>") == "```\n```\n\nafter"
