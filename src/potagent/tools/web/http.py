"""Shared stdlib HTTP transport and decoding helpers for web tools."""

from __future__ import annotations

import re
import zlib
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from potagent import __version__

DEFAULT_USER_AGENT = (
    f"Mozilla/5.0 (compatible; Potagent/{__version__}; "
    "+https://github.com/daniandtheweb/potagent)"
)
# A realistic desktop-browser UA. Search endpoints (e.g. DuckDuckGo HTML)
# refuse requests that identify themselves as bots, so web_search sends this
# instead of DEFAULT_USER_AGENT to look like an ordinary browser session.
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
MAX_DOWNLOAD_BYTES = 2_000_000

_TEXT_MIME_PREFIXES = ("text/",)
_TEXT_MIME_EXACT = frozenset(
    {
        "application/json",
        "application/xml",
        "application/xhtml+xml",
        "application/javascript",
        "application/x-javascript",
        "application/ecmascript",
        "application/ld+json",
    }
)


def _validate_http_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL must not be empty")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Only http:// and https:// URLs are supported: {url!r}")
    return cleaned


def http_get(
    url: str,
    *,
    timeout: float,
    accept: str,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    user_agent: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, str, bytes]:
    """Fetch an http/https URL and return (final_url, content_type, body_bytes).

    ``user_agent`` and ``extra_headers`` override the default request headers;
    web_search uses them to disguise the request as a regular browser.
    """
    target = _validate_http_url(url)
    headers = {
        "User-Agent": user_agent or DEFAULT_USER_AGENT,
        "Accept": accept,
        "Accept-Encoding": "gzip",
    }
    if extra_headers:
        headers.update(extra_headers)
    req = Request(target, headers=headers, method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            final_url = resp.geturl() or target
            content_type = resp.headers.get("Content-Type", "")
            content_encoding = resp.headers.get("Content-Encoding", "").lower()
            raw = resp.read(max_bytes + 1)
    except HTTPError as exc:
        raise ValueError(f"HTTP {exc.code} fetching {target}: {exc.reason}") from exc
    except URLError as exc:
        raise ValueError(f"Network error fetching {target}: {exc.reason}") from exc
    except (TimeoutError, OSError) as exc:
        raise ValueError(f"Request error fetching {target}: {exc}") from exc

    if "gzip" in content_encoding:
        raw = _gunzip_capped(raw, max_bytes)
    return final_url, content_type, raw[:max_bytes]


def _gunzip_capped(data: bytes, max_bytes: int) -> bytes:
    """Gunzip at most max_bytes of output.

    Capping the output defuses decompression bombs, and a stream cut short by
    the download limit still yields the part that did arrive.
    """
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        return decoder.decompress(data, max_bytes)
    except zlib.error:
        # Mislabelled Content-Encoding: the body was not gzip after all.
        return data


def decode_bytes(data: bytes, content_type: str) -> str:
    """Decode HTTP response bytes using charset from Content-Type or UTF-8."""
    match = re.search(r"charset=([^\s;\"']+)", content_type, flags=re.IGNORECASE)
    if match:
        encoding = match.group(1).strip()
        try:
            return data.decode(encoding, errors="replace")
        except LookupError:
            pass
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


def is_text_mime(mime: str, data: bytes) -> bool:
    """Return True if the MIME type and sample bytes represent readable text."""
    if "\x00" in data[:1024].decode("latin-1", errors="ignore"):
        return False
    base = mime.split(";", 1)[0].strip().lower()
    if not base:
        return True
    if base.startswith(_TEXT_MIME_PREFIXES) or base in _TEXT_MIME_EXACT:
        return True
    return base.endswith(("+json", "+xml"))
