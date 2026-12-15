"""Offline tests for potagent.tools.web (HTML conversion, web_fetch, web_search)."""

from __future__ import annotations

import contextlib
import gzip
import json
import tempfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from potagent.tools.registry import build_default_registry
from potagent.tools.web.html import html_to_main_text, html_to_text
from potagent.tools.web.http import _gunzip_capped
from potagent.tools.web.web_fetch import _request_url, web_fetch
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


@pytest.fixture(autouse=True)
def temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the saved pages out of the real temp folder."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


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
            body = "\n".join(f"line-{i} " + "x" * 40 for i in range(1, 2501)).encode()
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

        if self.path == "/wide.txt":
            body = ("short\n" + "x" * 3000 + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/next.html":
            body = (
                b"<html><head><title>Shop</title>"
                b'<meta name="description" content="A  shop   page">'
                b'<script type="application/ld+json">{"@type": "Product"}</script>'
                b"</head><body><div id='root'></div>"
                b'<script id="__NEXT_DATA__" type="application/json">'
                b'{"props": {"name": "Lamp"}}</script>'
                b'<script type="application/json">{broken</script>'
                b"</body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/app.html":
            body = (
                b"<html><body><div id='root'></div><script>app()</script></body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/formfeed.txt":
            body = b"one\r\ntwo\x0cstill two\nthree\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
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


@contextlib.contextmanager
def fixture_server() -> Iterator[str]:
    """The fixture handler on a local port; yields its base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def full_page(out: str) -> Path:
    """The file a result names as the full page."""
    return Path(out.rsplit("Full page: ", 1)[1].removesuffix("]"))


def test_web_fetch_html_gzip_json_and_errors() -> None:
    with fixture_server() as base:
        html_out = web_fetch(f"{base}/gzip.html")
        assert html_out.splitlines()[:3] == [
            f"URL: {base}/gzip.html",
            "Title: Gzip Page",
            "1: # Hello Web",
        ]
        assert f"[the guide]({base}/docs/intro)" in html_out
        assert "ignored" not in html_out
        assert "Full page" not in html_out

        json_out = web_fetch(f"{base}/data.json")
        assert '2:   "name": "potagent",' in json_out

        with pytest.raises(ValueError, match="it is image/png"):
            web_fetch(f"{base}/binary.png")
        with pytest.raises(ValueError, match="HTTP 404"):
            web_fetch(f"{base}/missing")
        with pytest.raises(ValueError, match="http://"):
            web_fetch("file:///etc/passwd")


def test_a_long_page_is_saved_whole_to_a_file() -> None:
    with fixture_server() as base:
        out = web_fetch(f"{base}/long.txt")
    lines = out.split("\n")
    assert lines[1] == f"1: line-1 {'x' * 40}"
    assert len(out.encode()) < 51 * 1024
    shown = len(lines) - 2
    saved = full_page(out)
    assert lines[-1] == f"[Showing lines 1-{shown} of 2500. Full page: {saved}]"
    assert saved.read_text().split("\n")[2499] == f"line-2500 {'x' * 40}"


def test_a_cut_line_also_points_to_the_file() -> None:
    with fixture_server() as base:
        out = web_fetch(f"{base}/wide.txt")
    assert f"2: {'x' * 2000} ... [line cut]" in out
    assert "x" * 3000 in full_page(out).read_text()


def test_web_fetch_splits_lines_on_newlines_only() -> None:
    with fixture_server() as base:
        out = web_fetch(f"{base}/formfeed.txt")
    assert out.split("\n")[1:] == ["1: one", "2: two\x0cstill two", "3: three"]


def test_web_fetch_explains_an_empty_script_page() -> None:
    with fixture_server() as base:
        out = web_fetch(f"{base}/app.html")
    assert out.split("\n")[1:] == [
        "[No readable text: the page may need JavaScript, or the site blocks "
        "automated access. Look for another source.]"
    ]


def test_web_fetch_shows_the_data_a_script_page_embeds() -> None:
    with fixture_server() as base:
        out = web_fetch(f"{base}/next.html")
    assert out.split("\n") == [
        f"URL: {base}/next.html",
        "Title: Shop",
        "[The page has no readable text without JavaScript; this is the "
        "description and data embedded in its HTML.]",
        "1: Description: A shop page",
        "2: ",
        "3: ## application/ld+json",
        "4: ",
        "5: {",
        '6:   "@type": "Product"',
        "7: }",
        "8: ",
        "9: ## __NEXT_DATA__",
        "10: ",
        "11: {",
        '12:   "props": {',
        '13:     "name": "Lamp"',
        "14:   }",
        "15: }",
    ]


def test_web_fetch_says_when_the_download_was_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("potagent.tools.web.web_fetch.MAX_DOWNLOAD_BYTES", 100)
    with fixture_server() as base:
        assert "was downloaded" in web_fetch(f"{base}/long.txt")
        assert "was downloaded" not in web_fetch(f"{base}/data.json")


def test_github_files_are_fetched_raw_and_fragments_dropped() -> None:
    assert (
        _request_url("https://github.com/ggml-org/llama.cpp/blob/master/README.md")
        == "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/README.md"
    )
    assert _request_url(" https://example.com/a#part ") == "https://example.com/a"
    assert _request_url("https://github.com/ggml-org/llama.cpp") == (
        "https://github.com/ggml-org/llama.cpp"
    )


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
    parsed = parse_ddg_html(ddg_html)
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
    calls: list[str] = []

    def _fake(text: str) -> str:
        calls.append(text)
        return "result"

    monkeypatch.setattr("potagent.tools.web.web_search.web_search", _fake)
    monkeypatch.setattr("potagent.tools.web.web_fetch.web_fetch", _fake)
    reg = build_default_registry(tmp_path)

    assert (
        reg.execute("web_search", json.dumps({"query": "potagent"})).output == "result"
    )
    assert (
        reg.execute("web_fetch", json.dumps({"url": "https://a.b"})).output == "result"
    )
    assert calls == ["potagent", "https://a.b"]
    assert "The current year is" in next(
        spec.description for spec in reg.list_tools() if spec.name == "web_search"
    )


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


def test_web_fetch_keeps_only_the_main_content() -> None:
    with fixture_server() as base:
        out = web_fetch(f"{base}/article.html#step-5")
    assert out.splitlines()[:3] == [
        f"URL: {base}/article.html",
        "Title: Guide",
        "1: # Install guide",
    ]
    assert "Finally, restart the daemon." in out
    assert "Pricing" not in out and "Copyright Example" not in out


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
