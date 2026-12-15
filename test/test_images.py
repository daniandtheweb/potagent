"""Tests for image loading, pasted paths, and multimodal message content."""

from __future__ import annotations

from pathlib import Path

import pytest

from potagent.images import (
    MAX_IMAGE_BYTES,
    ImageAttachment,
    build_user_content,
    image_dimensions,
    load_image_file,
    message_image_count,
    message_text,
    next_image_number,
    parse_pasted_image_paths,
    sniff_image_mime,
    sniff_unsupported_media,
    split_user_content,
    without_images,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16


def test_sniff_and_load_image_file(tmp_path: Path) -> None:
    assert sniff_image_mime(PNG) == "image/png"
    assert sniff_image_mime(JPEG) == "image/jpeg"
    assert sniff_image_mime(b"GIF89a" + b"\x00" * 8) == "image/gif"
    assert sniff_image_mime(b"BM\x10\x00\x00\x00\x00\x00\x00\x00\x36") == "image/bmp"
    # Text that happens to start with "BM" is not a bitmap.
    assert sniff_image_mime(b"BMW is a car maker") is None
    assert sniff_image_mime(b"") is None

    shot = tmp_path / "shot.png"
    shot.write_bytes(PNG)
    image = load_image_file(shot)
    assert image == ImageAttachment.from_bytes("image/png", PNG)
    assert image.data_url.startswith("data:image/png;base64,iVBORw0KGgo")
    assert (image.mime, image.size) == ("image/png", len(PNG))
    # Whatever the base64 padding, the size is that of the file.
    for extra in (b"", b"a", b"ab"):
        assert ImageAttachment.from_bytes("image/gif", PNG + extra).size == len(
            PNG
        ) + len(extra)

    with pytest.raises(ValueError, match="Image not found"):
        load_image_file(tmp_path / "missing.png")
    notes = tmp_path / "notes.png"
    notes.write_text("just text", encoding="utf-8")
    with pytest.raises(ValueError, match="Not a PNG, JPEG, GIF or BMP"):
        load_image_file(notes)
    big = tmp_path / "big.png"
    with big.open("wb") as fh:
        fh.write(PNG)
        fh.truncate(MAX_IMAGE_BYTES + 1)
    with pytest.raises(ValueError, match="Image too large"):
        load_image_file(big)


def test_parse_pasted_image_paths(tmp_path: Path) -> None:
    plain = tmp_path / "a.png"
    spaced = tmp_path / "my shot.jpg"
    plain.write_bytes(PNG)
    spaced.write_bytes(JPEG)
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")

    assert parse_pasted_image_paths(str(plain), tmp_path) == [plain]
    assert parse_pasted_image_paths(f"  {plain}\n", tmp_path) == [plain]
    # The ways terminals write a dropped path with a space in it.
    assert parse_pasted_image_paths(str(spaced), tmp_path) == [spaced]
    assert parse_pasted_image_paths(f"'{spaced}'", tmp_path) == [spaced]
    escaped = str(spaced).replace(" ", "\\ ")
    assert parse_pasted_image_paths(escaped, tmp_path) == [spaced]
    uri = f"file://{str(spaced).replace(' ', '%20')}"
    assert parse_pasted_image_paths(uri, tmp_path) == [spaced]
    # Several files dropped at once, and a path relative to the workspace.
    assert parse_pasted_image_paths(f"{plain} '{spaced}'", tmp_path) == [plain, spaced]
    assert parse_pasted_image_paths("a.png", tmp_path) == [plain]

    assert parse_pasted_image_paths("look at this", tmp_path) is None
    assert parse_pasted_image_paths("notes.txt", tmp_path) is None
    assert parse_pasted_image_paths(f"{plain} notes.txt", tmp_path) is None
    assert parse_pasted_image_paths("it's a 'broken quote", tmp_path) is None
    assert parse_pasted_image_paths("", tmp_path) is None


def test_build_and_split_user_content() -> None:
    one = ImageAttachment.from_bytes("image/png", PNG)
    two = ImageAttachment.from_bytes("image/jpeg", JPEG)

    assert build_user_content(["plain prompt"], {}) == ("plain prompt", "plain prompt")

    text, content = build_user_content(
        ["compare ", 1, " with ", 2, " please"], {1: one, 2: two}
    )
    assert text == "compare [Image #1] with [Image #2] please"
    assert content == [
        {"type": "text", "text": "compare [Image #1]"},
        {"type": "image_url", "image_url": {"url": one.data_url}},
        {"type": "text", "text": " with [Image #2]"},
        {"type": "image_url", "image_url": {"url": two.data_url}},
        {"type": "text", "text": " please"},
    ]
    assert split_user_content(content) == [
        "compare ",
        (1, one),
        " with ",
        (2, two),
        " please",
    ]

    # A chip whose image is gone stays as its label.
    assert build_user_content(["see ", 7], {}) == ("see [Image #7]", "see [Image #7]")
    assert split_user_content("just text") == ["just text"]
    assert split_user_content(None) == []


def test_message_helpers_ignore_image_data() -> None:
    image = ImageAttachment.from_bytes("image/png", PNG)
    _, content = build_user_content(["what is ", 3, "?"], {3: image})
    msg = {"role": "user", "content": content}

    assert message_text(msg) == "what is [Image #3]?"
    assert message_image_count(msg) == 1
    assert message_text({"role": "assistant", "content": None}) == ""
    assert message_image_count({"role": "user", "content": "hi"}) == 0

    plain = {"role": "assistant", "content": "ok"}
    stripped = without_images([msg, plain])
    assert stripped[0] == {"role": "user", "content": "what is [Image #3]?"}
    assert stripped[1] is plain
    assert isinstance(msg["content"], list)

    assert next_image_number([]) == 1
    assert next_image_number([msg]) == 4
    assert next_image_number([msg], taken=[9]) == 10
    # A label somebody only typed does not reserve a number.
    assert next_image_number([{"role": "user", "content": "[Image #50]"}]) == 1


def _png(width: int, height: int) -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00"
    )


def _jpeg(width: int, height: int) -> bytes:
    # SOI, an APP0 segment to skip, then the SOF0 frame header
    app0 = b"\xff\xe0\x00\x10" + b"JFIF\x00" + b"\x00" * 9
    sof0 = (
        b"\xff\xc0\x00\x11\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x03"
        + b"\x00" * 9
    )
    return b"\xff\xd8" + app0 + sof0


def test_image_dimensions() -> None:
    assert image_dimensions(_png(640, 480)) == (640, 480)
    assert image_dimensions(_jpeg(1920, 1080)) == (1920, 1080)
    gif = b"GIF89a" + (32).to_bytes(2, "little") + (16).to_bytes(2, "little")
    assert image_dimensions(gif) == (32, 16)

    bmp_head = b"BM" + b"\x00" * 4 + b"\x00" * 4 + b"\x36\x00\x00\x00"
    bmp = (
        bmp_head
        + (40).to_bytes(4, "little")
        + (100).to_bytes(4, "little")
        + (-50).to_bytes(4, "little", signed=True)
    )
    assert image_dimensions(bmp) == (100, 50)
    os2 = bmp_head + (12).to_bytes(4, "little") + (7).to_bytes(2, "little")
    os2 += (9).to_bytes(2, "little") + b"\x00" * 4
    assert image_dimensions(os2) == (7, 9)

    # A zero size is a broken header
    assert image_dimensions(_png(0, 480)) is None
    # Too short to hold the size, or not an image at all
    assert image_dimensions(PNG[:12]) is None
    assert image_dimensions(_jpeg(10, 10)[:20]) is None
    assert image_dimensions(b"hello") is None


def test_sniff_unsupported_media() -> None:
    assert sniff_unsupported_media(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "WebP image"
    assert sniff_unsupported_media(b"%PDF-1.7\n") == "PDF document"
    assert sniff_unsupported_media(b"II*\x00\x08\x00") == "TIFF image"
    assert sniff_unsupported_media(b"\x00\x00\x00\x1cftypavif") == "AVIF image"
    assert sniff_unsupported_media(b"\x00\x00\x00\x18ftypheic") == "HEIC image"
    # A RIFF file that is not WebP, such as a WAV, is left alone
    assert sniff_unsupported_media(b"RIFF\x00\x00\x00\x00WAVEfmt ") is None
    assert sniff_unsupported_media(PNG) is None
    assert sniff_unsupported_media(b"plain text") is None
