"""Tests for image chips in the TUI prompt: dropped files and clipboard paste."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from potagent.config import Config
from potagent.images import MAX_IMAGE_BYTES, ImageAttachment
from potagent.providers.llamacpp.client import LlamaClient
from potagent.tui.app import InlineTUI
from potagent.ui.prompt import split_image_chips
from test.providers.llamacpp.test_client import _mock_server
from test.tui.helpers import keys_from_text

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16


def _make_tui(url: str, workspace: Path, clipboard: list[bytes | None]) -> InlineTUI:
    client = LlamaClient(url)
    server = client.detect_server()
    models = client.list_models()
    return InlineTUI(
        config=Config(server_url=url, workspace=workspace),
        client=client,
        server=server,
        models=models,
        active_model=models[0].id if models else None,
        n_ctx=8192,
        out=io.StringIO(),
        size_fn=lambda: (100, 30),
        clipboard_fn=lambda _t: None,
        clipboard_image_fn=lambda: clipboard[0],
    )


def test_dropped_and_pasted_images_become_chips_and_are_sent(tmp_path: Path) -> None:
    shot = tmp_path / "my shot.png"
    shot.write_bytes(PNG)
    clipboard: list[bytes | None] = [None]

    with _mock_server("single") as (url, state):
        tui = _make_tui(url, tmp_path, clipboard)

        def key(kind: str, val: str = "") -> None:
            tui._process_key(kind, val, lambda: ("eof", ""), poll_stdin=False)

        # A file dragged into the terminal arrives as a paste of its path.
        key("paste", f"'{shot}'")
        assert split_image_chips(tui._prompt.text) == [1, " "]
        assert tui._hint_notice == "Attached [Image #1] (1 KB)"

        for kind, val in keys_from_text("what is this?"):
            key(kind, val)
        key("enter")

        png = ImageAttachment.from_bytes("image/png", PNG)
        sent = [
            {"type": "text", "text": "[Image #1]"},
            {"type": "image_url", "image_url": {"url": png.data_url}},
            {"type": "text", "text": " what is this?"},
        ]
        assert tui.messages[0] == {"role": "user", "content": sent}
        # The chip, the history and the tree share one copy of the image.
        in_history = tui.messages[0]["content"][1]["image_url"]["url"]
        assert tui._images[1].data_url is in_history
        assert (
            tui._tree.nodes[2].messages[0]["content"][1]["image_url"]["url"]
            is in_history
        )
        assert any(
            e.kind == "user" and e.text == "[Image #1] what is this?"
            for e in tui._chat_entries
        )
        posts: list[dict[str, Any]] = [
            req[3] for req in state.requests if req[1] == "/v1/chat/completions"
        ]
        assert {"role": "user", "content": sent} in posts[-1]["messages"]
        assert tui._prompt.text == ""

        # Ctrl+V takes the picture on the clipboard; numbers go on counting.
        key("ctrl+v")
        assert tui._hint_notice == "No image in clipboard"
        assert tui._prompt.text == ""
        clipboard[0] = JPEG
        key("ctrl+v")
        assert split_image_chips(tui._prompt.text) == [2, " "]
        assert tui._images[2] == ImageAttachment.from_bytes("image/jpeg", JPEG)
        key("backspace")
        key("backspace")
        assert tui._prompt.text == ""
        clipboard[0] = JPEG + b"\x00" * MAX_IMAGE_BYTES
        key("ctrl+v")
        assert tui._hint_notice == "Clipboard image too large (over 20 MB)"
        assert tui._prompt.text == ""

        # A prompt recalled from history still carries its image.
        key("up")
        assert split_image_chips(tui._prompt.text) == [1, " what is this?"]
        key("ctrl+u")
        # Also after a resume, when this run has never seen the image.
        tui._images.clear()
        key("up")
        assert split_image_chips(tui._prompt.text) == [1, " what is this?"]
        assert tui._images == {1: png}
        key("ctrl+u")

        # Branching from the prompt restores the chip from the saved message,
        # as after a resume, when this run has never seen the image.
        tui._images.clear()
        tui._navigate_to_tree_node(1)
        assert split_image_chips(tui._prompt.text) == [1, " what is this?"]
        assert tui._images == {1: png}
        # The restored chip shares the tree's copy of the image.
        in_tree = tui._tree.nodes[2].messages[0]["content"][1]["image_url"]["url"]
        assert tui._images[1].data_url is in_tree
        key("ctrl+u")

        # Ordinary pasted text is still text.
        key("paste", "look at my shot.png please")
        assert tui._prompt.text == "look at my shot.png please"
        key("ctrl+u")


def test_images_are_refused_for_a_model_without_vision(tmp_path: Path) -> None:
    shot = tmp_path / "shot.png"
    shot.write_bytes(PNG)

    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, tmp_path, [PNG])
        tui.vision = False
        tui.active_model = "text-only"

        def key(kind: str, val: str = "") -> None:
            tui._process_key(kind, val, lambda: ("eof", ""), poll_stdin=False)

        key("paste", str(shot))
        assert tui._prompt.text == str(shot)
        assert tui._hint_notice == "text-only has no vision support"
        key("ctrl+u")
        key("ctrl+v")
        assert tui._prompt.text == ""
        assert tui._hint_notice == "text-only has no vision support"
        assert tui._images == {}
