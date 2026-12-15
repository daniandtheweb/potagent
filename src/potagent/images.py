"""Image attachments: format detection, loading, and multimodal message content."""

from __future__ import annotations

import base64
import contextlib
import json
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

MAX_IMAGE_BYTES = 20 * 1024 * 1024
# What one image costs in context depends on the model's vision projector and
# is only known once the server has read it, so the estimate is a flat guess.
IMAGE_TOKEN_ESTIMATE = 1_000
MAX_PASTED_PATHS = 16

_IMAGE_LABEL_RE = re.compile(r"\[Image #(\d+)\]")
_TRAILING_LABEL_RE = re.compile(r"\[Image #(\d+)\]$")
_DATA_URL_PREFIX_RE = re.compile(r"data:image/[\w.+-]+;base64,")


@dataclass(frozen=True, slots=True)
class ImageAttachment:
    """An image ready to be sent to a vision model.

    It is kept as a base64 data URL, the form llama-server accepts, and
    nothing else: the prompt chip, the history and every tree snapshot then
    share that one string instead of each holding the image again.
    """

    data_url: str

    @classmethod
    def from_bytes(cls, mime: str, data: bytes) -> ImageAttachment:
        """Wrap the bytes of an image file of the given MIME type."""
        return cls(f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}")

    @property
    def mime(self) -> str:
        """The MIME type, such as "image/png"."""
        return self.data_url[len("data:") : self.data_url.index(";")]

    @property
    def size(self) -> int:
        """The size of the image file in bytes."""
        encoded = len(self.data_url) - self.data_url.index(",") - 1
        padding = 2 if self.data_url.endswith("==") else self.data_url.endswith("=")
        return encoded * 3 // 4 - padding


def image_label(number: int) -> str:
    """The text that stands for an attached image, such as "[Image #1]"."""
    return f"[Image #{number}]"


def sniff_image_mime(data: bytes) -> str | None:
    """The MIME type of image bytes read from their first bytes, or None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    # "BM" alone also starts ordinary text; the reserved bytes must be zero
    if data.startswith(b"BM") and data[6:10] == b"\x00\x00\x00\x00":
        return "image/bmp"
    return None


def sniff_unsupported_media(data: bytes) -> str | None:
    """What kind of file the bytes are when it looks like media llama.cpp can't take.

    Returns a name such as "WebP image" or "PDF document", or None. llama.cpp
    reads images with stb_image, which has no WebP, TIFF, HEIC or AVIF
    decoder (WebP only works on builds with the video decoder), and it takes
    no documents at all.
    """
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "WebP image"
    if data.startswith(b"%PDF-"):
        return "PDF document"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "TIFF image"
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"avif", b"avis"):
            return "AVIF image"
        if brand in (b"heic", b"heix", b"mif1", b"msf1"):
            return "HEIC image"
    return None


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """Width and height from a JPEG's frame header, found by walking its segments."""
    pos = 2
    while pos + 9 <= len(data):
        if data[pos] != 0xFF:
            return None
        marker = data[pos + 1]
        # Fill bytes and markers that carry no length
        if marker == 0xFF or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            pos += 1 if marker == 0xFF else 2
            continue
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        # SOF0-SOF15 hold the size; C4, C8 and CC are other tables
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height = int.from_bytes(data[pos + 5 : pos + 7], "big")
            width = int.from_bytes(data[pos + 7 : pos + 9], "big")
            return width, height
        pos += 2 + length
    return None


def _image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Width and height as the header states them, which may be zero."""
    mime = sniff_image_mime(data)
    if mime == "image/png" and len(data) >= 24:
        return (
            int.from_bytes(data[16:20], "big"),
            int.from_bytes(data[20:24], "big"),
        )
    if mime == "image/gif" and len(data) >= 10:
        return (
            int.from_bytes(data[6:8], "little"),
            int.from_bytes(data[8:10], "little"),
        )
    if mime == "image/bmp" and len(data) >= 26:
        header_size = int.from_bytes(data[14:18], "little")
        # The old OS/2 header stores 16-bit sizes
        if header_size == 12:
            return (
                int.from_bytes(data[18:20], "little"),
                int.from_bytes(data[20:22], "little"),
            )
        # A negative height means the rows are stored top-down
        return (
            int.from_bytes(data[18:22], "little", signed=True),
            abs(int.from_bytes(data[22:26], "little", signed=True)),
        )
    if mime == "image/jpeg":
        return _jpeg_dimensions(data)
    return None


def image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Width and height in pixels, read from the start of an image file.

    Only the header is read, so the first bytes of the file are enough: a
    few dozen for PNG, GIF and BMP. A JPEG keeps its size after its metadata
    segments, which can take tens of KB. Returns None when the size can't be
    found in the bytes given.
    """
    size = _image_dimensions(data)
    # A zero size is a broken or placeholder header, not a real image size
    if size is None or size[0] <= 0 or size[1] <= 0:
        return None
    return size


def is_image_file(path: Path) -> bool:
    """Whether path is a readable file in a supported image format."""
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            return sniff_image_mime(fh.read(16)) is not None
    except OSError:
        return False


def load_image_file(path: Path) -> ImageAttachment:
    """Read an image file, or raise ValueError saying why it cannot be used."""
    try:
        if not path.is_file():
            raise ValueError(f"Image not found: {path}")
        size = path.stat().st_size
        if size > MAX_IMAGE_BYTES:
            limit_mb = MAX_IMAGE_BYTES // (1024 * 1024)
            raise ValueError(f"Image too large (over {limit_mb} MB): {path.name}")
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read image {path}: {exc}") from exc
    mime = sniff_image_mime(data)
    if mime is None:
        raise ValueError(f"Not a PNG, JPEG, GIF or BMP image: {path.name}")
    return ImageAttachment.from_bytes(mime, data)


def _pasted_token_to_path(token: str, base: Path) -> Path:
    if token.startswith("file://"):
        token = unquote(urlparse(token).path)
    path = Path(token).expanduser()
    return path if path.is_absolute() else base / path


def parse_pasted_image_paths(text: str, base: Path) -> list[Path] | None:
    """The image files a paste names, or None when it is ordinary text.

    A file dragged into a terminal arrives as its path: bare, quoted,
    backslash-escaped or as a file:// URL, depending on the terminal. The
    paste counts as images only if every path in it is an image file.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 8192:
        return None
    readings: list[list[str]] = []
    if "\n" not in stripped:
        readings.append([stripped])
    with contextlib.suppress(ValueError):
        readings.append(shlex.split(stripped))
    readings.append(stripped.splitlines())

    for tokens in readings:
        if not tokens or len(tokens) > MAX_PASTED_PATHS:
            continue
        try:
            paths = [_pasted_token_to_path(tok, base) for tok in tokens]
        except (OSError, RuntimeError, ValueError):
            continue
        if all(is_image_file(p) for p in paths):
            return paths
    return None


def format_image_size(n_bytes: int) -> str:
    """A file size for a short notice, such as "340 KB" or "2.1 MB"."""
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, n_bytes // 1024)} KB"


def _image_part(image: ImageAttachment) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": image.data_url}}


def _is_image_part(part: Any) -> bool:
    return isinstance(part, Mapping) and part.get("type") == "image_url"


def build_user_content(
    parts: Sequence[str | int],
    images: Mapping[int, ImageAttachment],
) -> tuple[str, str | list[dict[str, Any]]]:
    """Turn prompt text and image numbers into (shown text, message content).

    Each image follows the text that ends with its label, so the model can
    tell which picture "[Image #2]" is. Without images the content is the
    plain text.
    """
    shown: list[str] = []
    pending: list[str] = []
    content: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, str):
            pending.append(part)
            continue
        pending.append(image_label(part))
        image = images.get(part)
        if image is None:
            continue
        content.append({"type": "text", "text": "".join(pending)})
        content.append(_image_part(image))
        shown.extend(pending)
        pending = []
    shown.extend(pending)
    text = "".join(shown)
    if not content:
        return text, text
    if pending:
        content.append({"type": "text", "text": "".join(pending)})
    return text, content


def build_tool_content(
    text: str, images: Sequence[ImageAttachment]
) -> str | list[dict[str, Any]]:
    """The content of a tool result: its text, then any images it shows."""
    if not images:
        return text
    return [{"type": "text", "text": text}, *(_image_part(image) for image in images)]


def _attachment_from_data_url(url: Any) -> ImageAttachment | None:
    if not isinstance(url, str) or _DATA_URL_PREFIX_RE.match(url) is None:
        return None
    return ImageAttachment(url)


def split_user_content(content: Any) -> list[str | tuple[int, ImageAttachment]]:
    """The reverse of build_user_content: text and (number, image) pairs."""
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []
    out: list[str | tuple[int, ImageAttachment]] = []
    for part in content:
        if not isinstance(part, Mapping):
            continue
        if part.get("type") == "text":
            out.append(str(part.get("text") or ""))
            continue
        if not _is_image_part(part) or not out or not isinstance(out[-1], str):
            continue
        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, Mapping) else None
        image = _attachment_from_data_url(url)
        label = _TRAILING_LABEL_RE.search(out[-1])
        if image is None or label is None:
            continue
        out[-1] = out[-1][: label.start()]
        out.append((int(label.group(1)), image))
    return out


def message_text(msg: Mapping[str, Any]) -> str:
    """The text of a chat message, with any images left out."""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list) and all(isinstance(p, Mapping) for p in content):
        return "".join(
            str(p.get("text") or "") for p in content if p.get("type") == "text"
        )
    return json.dumps(content, ensure_ascii=False)


def message_image_count(msg: Mapping[str, Any]) -> int:
    """How many images a chat message carries."""
    content = msg.get("content")
    if not isinstance(content, list):
        return 0
    return sum(1 for part in content if _is_image_part(part))


def without_images(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages with every image dropped; their labels stay in the text."""
    return [
        {**msg, "content": message_text(msg)} if message_image_count(msg) else msg
        for msg in messages
    ]


def next_image_number(
    messages: Iterable[Mapping[str, Any]],
    taken: Iterable[int] = (),
) -> int:
    """The first image number used neither in the conversation nor in taken."""
    highest = max(taken, default=0)
    for msg in messages:
        if not message_image_count(msg):
            continue
        for match in _IMAGE_LABEL_RE.finditer(message_text(msg)):
            highest = max(highest, int(match.group(1)))
    return highest + 1
