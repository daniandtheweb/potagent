"""Tests for potagent.ui.banner startup header rendering."""

from __future__ import annotations

from potagent.ui.ansi import CYAN, GREEN, display_width, strip_ansi
from potagent.ui.banner import render_banner


def test_render_banner_plain_and_colored() -> None:
    plain = render_banner(
        version="0.1.0",
        server_url="http://127.0.0.1:9931",
        server_label="llama-server (router)",
        use_color=False,
    )
    assert plain == [
        "Potagent v0.1.0 · Private Open Tiny Agent",
        "● http://127.0.0.1:9931 · llama-server (router)",
        "/ commands · tab complete · esc interrupt · ctrl+c x2 quit",
        "",
    ]
    for line in plain:
        assert strip_ansi(line) == line

    colored = render_banner(
        version="0.1.0",
        server_url="http://127.0.0.1:9931",
        server_label="llama-server",
        use_color=True,
    )
    assert CYAN in colored[0]
    assert GREEN in colored[1]
    assert CYAN in colored[2]
    assert [strip_ansi(line) for line in colored] == [
        "Potagent v0.1.0 · Private Open Tiny Agent",
        "● http://127.0.0.1:9931 · llama-server",
        "/ commands · tab complete · esc interrupt · ctrl+c x2 quit",
        "",
    ]


def test_render_banner_with_optional_icon() -> None:
    icon = [
        "████",
        "█  █",
        "████",
    ]
    lines = render_banner(
        version="0.1.0",
        server_url="http://127.0.0.1:9931",
        server_label="llama-server (router)",
        icon=icon,
        use_color=False,
    )
    assert display_width("████  Potagent") > 4
    assert lines == [
        "████  Potagent v0.1.0 · Private Open Tiny Agent",
        "█  █  ● http://127.0.0.1:9931 · llama-server (router)",
        "████  / commands · tab complete · esc interrupt · ctrl+c x2 quit",
        "",
    ]
