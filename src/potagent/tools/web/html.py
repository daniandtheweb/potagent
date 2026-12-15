"""HTML-to-Markdown conversion helpers for web tools."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from urllib.parse import urljoin

_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
# Page chrome dropped when extracting the main content.
_BOILERPLATE_TAGS = frozenset({"nav", "aside", "footer", "button", "select", "dialog"})
_MAIN_RE = re.compile(r"<main[\s>]|\brole\s*=\s*[\"']?main\b", re.IGNORECASE)
_ARTICLE_RE = re.compile(r"<article[\s>]", re.IGNORECASE)
# A main-content extraction shorter than this is distrusted (mis-tagged or
# script-rendered page) and a less aggressive pass is tried instead.
_MIN_MAIN_CHARS = 200
# Elements allowed inside <head>; any other start tag implicitly closes it,
# as browsers do for pages that omit </head> (or <body>).
_HEAD_TAGS = frozenset(
    {"title", "meta", "link", "base", "script", "style", "noscript", "template"}
)
# Where pages keep a summary for search engines and link previews
_DESCRIPTION_NAMES = frozenset({"description", "og:description", "twitter:description"})
_JSON_TYPES = frozenset({"application/json", "application/ld+json"})
_HEADING_TAGS = {f"h{i}": i for i in range(1, 7)}
_INLINE_CODE_TAGS = frozenset({"code", "kbd", "samp", "tt"})
# Structural tags that cannot sit inside inline code; one of these means the
# code element was left unclosed, so it is ended there instead of swallowing
# the rest of the page.
_CODE_BREAKING_TAGS = frozenset({"pre", "ul", "ol", "li", "hr", "td", "th"})
_CODE_LANG_RE = re.compile(r"(?:^|\s)(?:language|lang)-([\w+#.-]+)")
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "nav",
        "aside",
        "blockquote",
        "table",
        "tr",
        "dl",
        "dt",
        "dd",
        "address",
        "figure",
        "figcaption",
    }
)


class _ReadableHTMLParser(HTMLParser):
    """Convert HTML pages into clean readable text/Markdown."""

    def __init__(
        self,
        *,
        base_url: str = "",
        strip_boilerplate: bool = False,
        main_tags: frozenset[str] = frozenset(),
    ) -> None:
        """Convert a whole page, or only its main content.

        strip_boilerplate drops navigation, sidebars, footers, and controls.
        A non-empty main_tags keeps only text inside those elements (or any
        element with role="main").
        """
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title = ""
        self.trimmed = False
        self._strip_boilerplate = strip_boilerplate
        self._main_tags = main_tags
        self._main_tag: str | None = None
        self._main_nest = 0
        self._parts: list[str] = []
        self._skip_depth = 0
        self._in_head = False
        self._in_title = False
        self._title_parts: list[str] = []
        self._pre_depth = 0
        # Opening fence line of the current <pre>: None once its newline is
        # written, else the language emitted so far ("" = none yet).
        self._pre_header: str | None = None
        self._code_parts: list[str] | None = None
        self._code_nest = 0
        self._list_stack: list[tuple[str, int]] = []
        self._link_href: str | None = None
        self._link_parts: list[str] | None = None
        self._in_cell = False

    def _append(self, text: str) -> None:
        if self._link_parts is not None:
            self._link_parts.append(text)
        else:
            self._parts.append(text)

    def _ensure_newlines(self, count: int) -> None:
        if self._link_parts is not None:
            return
        tail = "".join(self._parts[-4:]) if self._parts else ""
        existing = len(tail) - len(tail.rstrip("\n"))
        if existing < count:
            self._parts.append("\n" * (count - existing))

    def _is_skipped(self, tag: str) -> bool:
        return tag in _SKIP_TAGS or (
            self._strip_boilerplate and tag in _BOILERPLATE_TAGS
        )

    def _track_main_start(self, tag: str, attr_map: dict[str, str]) -> bool:
        """Follow main-content nesting; return True when the tag is inside it."""
        if self._main_tag is None:
            if tag in self._main_tags or attr_map.get("role", "").lower() == "main":
                self._main_tag = tag
                self._main_nest = 1
            return False
        if tag == self._main_tag:
            self._main_nest += 1
        return True

    def _track_main_end(self, tag: str) -> bool:
        if self._main_tag is None:
            return False
        if tag == self._main_tag:
            self._main_nest -= 1
            if self._main_nest == 0:
                if self._code_parts is not None:
                    self._end_code()
                if self._link_parts is not None:
                    self._end_link()
                self._main_tag = None
                self._ensure_newlines(2)
                return False
        return True

    def _handle_skip_or_head_start(self, tag: str) -> bool:
        if self._is_skipped(tag):
            self._skip_depth += 1
            if tag in _BOILERPLATE_TAGS:
                self.trimmed = True
            return True
        if self._skip_depth:
            return True
        if tag == "head":
            self._in_head = True
            return True
        if tag == "title":
            self._in_title = True
            self._title_parts.clear()
            return True
        if self._in_head and tag not in _HEAD_TAGS:
            self._in_head = False
        return self._in_head

    def _start_list(self, tag: str) -> None:
        self._ensure_newlines(1 if self._list_stack else 2)
        self._list_stack.append((tag, 0))

    def _start_list_item(self) -> None:
        self._ensure_newlines(1)
        indent = "  " * max(0, len(self._list_stack) - 1)
        if self._list_stack and self._list_stack[-1][0] == "ol":
            kind, count = self._list_stack[-1]
            count += 1
            self._list_stack[-1] = (kind, count)
            self._append(f"{indent}{count}. ")
        else:
            self._append(f"{indent}- ")

    def _start_link(self, attr_map: dict[str, str]) -> None:
        # Anchors cannot nest: a new <a> closes one left open, keeping its text.
        if self._link_parts is not None:
            self._end_link()
        href = attr_map.get("href", "").strip()
        if (
            href
            and not href.startswith("#")
            and not href.lower().startswith("javascript:")
        ):
            resolved = urljoin(self.base_url, href) if self.base_url else href
            self._link_href = resolved
            self._link_parts = []

    def _handle_body_starttag(self, tag: str, attr_map: dict[str, str]) -> None:
        if tag == "br":
            self._append("\n")
        elif tag == "hr":
            self._ensure_newlines(2)
            self._append("---\n\n")
        elif tag in _HEADING_TAGS:
            self._ensure_newlines(2)
            self._append("#" * _HEADING_TAGS[tag] + " ")
        elif tag == "pre":
            self._ensure_newlines(2)
            self._pre_depth += 1
            if self._pre_depth == 1:
                self._pre_header = _code_language(attr_map)
                self._append("```" + self._pre_header)
        elif tag in ("ul", "ol"):
            self._start_list(tag)
        elif tag == "li":
            self._start_list_item()
        elif tag in ("td", "th"):
            if self._in_cell:
                self._append(" | ")
            self._in_cell = True
        elif tag == "tr":
            self._in_cell = False
            self._ensure_newlines(1)
        elif tag == "a":
            self._start_link(attr_map)
        elif tag in _BLOCK_TAGS:
            self._ensure_newlines(2 if tag in ("p", "blockquote") else 1)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self._handle_skip_or_head_start(tag):
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if self._main_tags and not self._track_main_start(tag, attr_map):
            return
        if self._handle_code_starttag(tag, attr_map):
            return
        self._handle_body_starttag(tag, attr_map)

    def _breaks_inline_code(self, tag: str) -> bool:
        return tag in _BLOCK_TAGS or tag in _HEADING_TAGS or tag in _CODE_BREAKING_TAGS

    def _handle_code_starttag(self, tag: str, attr_map: dict[str, str]) -> bool:
        """Track code elements; return True when the tag needs no further handling."""
        if self._pre_depth:
            # <pre><code class="language-x">: the language goes on the fence.
            if tag == "code" and self._pre_header == "":
                self._pre_header = _code_language(attr_map)
                self._append(self._pre_header)
            return tag in _INLINE_CODE_TAGS
        if self._code_parts is not None:
            if self._breaks_inline_code(tag):
                self._end_code()
                return False
            if tag in _INLINE_CODE_TAGS:
                self._code_nest += 1
            elif tag == "br":
                self._code_parts.append(" ")
            # Other markup inside inline code (highlight spans, links) is dropped.
            return True
        if tag in _INLINE_CODE_TAGS:
            self._code_parts = []
            self._code_nest = 1
            return True
        return False

    def _handle_code_endtag(self, tag: str) -> bool:
        if self._code_parts is None:
            return False
        if self._breaks_inline_code(tag):
            self._end_code()
            return False
        if tag in _INLINE_CODE_TAGS:
            self._code_nest -= 1
            if self._code_nest == 0:
                self._end_code()
        return True

    def _end_code(self) -> None:
        """Emit buffered inline code as a Markdown code span."""
        text = re.sub(r"\s+", " ", "".join(self._code_parts or ())).strip()
        self._code_parts = None
        self._code_nest = 0
        if not text:
            return
        # A span is delimited by one more backtick than its longest inner run.
        longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
        fence = "`" * (longest + 1)
        pad = " " if text.startswith("`") or text.endswith("`") else ""
        self._append(f"{fence}{pad}{text}{pad}{fence}")

    def _handle_skip_or_head_end(self, tag: str) -> bool:
        if self._is_skipped(tag):
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return True
        if self._skip_depth:
            return True
        if tag == "title":
            if self._in_title:
                self.title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
                self._in_title = False
            return True
        if tag == "head":
            self._in_head = False
            return True
        return self._in_head

    def _end_link(self) -> None:
        assert self._link_parts is not None
        label = re.sub(r"\s+", " ", "".join(self._link_parts)).strip()
        href = self._link_href or ""
        self._link_parts = None
        self._link_href = None
        if label and href and label != href:
            self._append(f"[{label}]({href})")
        elif href and not label:
            self._append(href)
        elif label:
            self._append(label)

    def _end_pre(self) -> None:
        if self._pre_depth > 0:
            self._pre_depth -= 1
            if self._pre_depth == 0:
                self._pre_header = None
                self._ensure_newlines(1)
                self._append("```\n\n")

    def _end_list(self) -> None:
        if self._list_stack:
            self._list_stack.pop()
        self._ensure_newlines(1 if self._list_stack else 2)

    def _handle_body_endtag(self, tag: str) -> None:
        if tag == "a" and self._link_parts is not None:
            self._end_link()
        elif tag == "pre":
            self._end_pre()
        elif tag in ("ul", "ol"):
            self._end_list()
        elif tag == "li":
            self._ensure_newlines(1)
        elif tag in _HEADING_TAGS:
            self._ensure_newlines(2)
        elif tag in _BLOCK_TAGS:
            if tag == "tr":
                self._in_cell = False
            self._ensure_newlines(2 if tag in ("p", "blockquote") else 1)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._handle_skip_or_head_end(tag):
            return
        if self._main_tags and not self._track_main_end(tag):
            return
        if self._handle_code_endtag(tag):
            return
        self._handle_body_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._in_head:
            if not data.strip():
                return
            # Bare text cannot live in <head>; like a body tag, it ends it.
            self._in_head = False
        if self._main_tags and self._main_tag is None:
            if data.strip():
                self.trimmed = True
            return
        if self._pre_depth > 0:
            if self._pre_header is not None:
                # Close the fence line; like browsers, drop the one newline
                # that may directly follow <pre>.
                self._pre_header = None
                self._append("\n")
                data = data.removeprefix("\n")
            self._append(data)
            return
        if self._code_parts is not None:
            self._code_parts.append(data)
            return
        collapsed = re.sub(r"\s+", " ", data)
        if not collapsed or collapsed == " ":
            if self._link_parts is not None:
                if self._link_parts and not self._link_parts[-1].endswith((" ", "\n")):
                    self._link_parts.append(" ")
            elif self._parts and not self._parts[-1].endswith((" ", "\n", "\t")):
                self._parts.append(" ")
            return
        self._append(collapsed)

    def get_text(self) -> str:
        if self._code_parts is not None:
            self._end_code()
        raw = "".join(self._parts)
        lines = [line.rstrip() for line in raw.splitlines()]
        cleaned: list[str] = []
        blank_run = 0
        for line in lines:
            if not line.strip():
                blank_run += 1
                if blank_run <= 1 and cleaned:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(line)
        return "\n".join(cleaned).strip()


def _code_language(attr_map: dict[str, str]) -> str:
    """Return the language named by a language-x / lang-x class, or ""."""
    match = _CODE_LANG_RE.search(attr_map.get("class", ""))
    return match.group(1) if match else ""


def _convert(
    raw_html: str,
    *,
    base_url: str,
    strip_boilerplate: bool = False,
    main_tags: frozenset[str] = frozenset(),
) -> tuple[str, str, bool]:
    parser = _ReadableHTMLParser(
        base_url=base_url, strip_boilerplate=strip_boilerplate, main_tags=main_tags
    )
    parser.feed(raw_html)
    parser.close()
    return parser.title, parser.get_text(), parser.trimmed


def html_to_text(raw_html: str, *, base_url: str = "") -> tuple[str, str]:
    """Extract (title, readable_markdown_text) from the whole HTML page."""
    title, text, _trimmed = _convert(raw_html, base_url=base_url)
    return title, text


def html_to_main_text(raw_html: str, *, base_url: str = "") -> tuple[str, str, bool]:
    """Extract (title, main_content_markdown, trimmed) from HTML.

    Keeps the <main> / role="main" region (else the <article> elements) and
    drops navigation, sidebars, footers, and controls. Falls back to less
    aggressive passes, ending with the whole page, when too little text is
    left. trimmed tells whether anything was actually left out.
    """
    passes: list[frozenset[str]] = []
    if _MAIN_RE.search(raw_html):
        passes.append(frozenset({"main"}))
    elif _ARTICLE_RE.search(raw_html):
        passes.append(frozenset({"article"}))
    passes.append(frozenset())

    for main_tags in passes:
        title, text, trimmed = _convert(
            raw_html, base_url=base_url, strip_boilerplate=True, main_tags=main_tags
        )
        if not trimmed:
            return title, text, False
        if len(text) >= _MIN_MAIN_CHARS:
            return title, text, True
    title, text = html_to_text(raw_html, base_url=base_url)
    return title, text, False


class _EmbeddedDataParser(HTMLParser):
    """Collects the page description and the JSON blocks in <script> tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.description = ""
        self.blocks: list[tuple[str, str]] = []
        self._block: tuple[str, list[str]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta" and not self.description:
            name = (attr_map.get("name") or attr_map.get("property", "")).lower()
            if name in _DESCRIPTION_NAMES:
                self.description = " ".join(attr_map.get("content", "").split())
        elif tag == "script" and attr_map.get("type", "").lower() in _JSON_TYPES:
            self._block = (attr_map.get("id") or attr_map["type"], [])

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._block is not None:
            label, parts = self._block
            self.blocks.append((label, "".join(parts)))
            self._block = None

    def handle_data(self, data: str) -> None:
        if self._block is not None:
            self._block[1].append(data)


def embedded_data(raw_html: str) -> str:
    """The description and JSON data a page carries for its scripts, as Markdown.

    Pages built by JavaScript often have no text of their own, but many
    embed their content as JSON (Next.js's __NEXT_DATA__, schema.org
    ld+json), and most have a description for search engines.
    """
    parser = _EmbeddedDataParser()
    parser.feed(raw_html)
    parser.close()
    parts: list[str] = []
    if parser.description:
        parts.append(f"Description: {parser.description}")
    for label, raw in parser.blocks:
        try:
            pretty = json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            continue
        parts.append(f"## {label}\n\n{pretty}")
    return "\n\n".join(parts)
