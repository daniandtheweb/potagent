"""Shared test helpers for Potagent TUI tests."""

from __future__ import annotations

import pytest

from potagent.tui.overlays import base
from potagent.ui.ansi import strip_ansi


def keys_from_text(text: str) -> list[tuple[str, str]]:
    """Convert literal text into simulated key-reader char events."""
    return [("char", ch) for ch in text]


def record_panels(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """
    The (title, plain body) of every info panel shown until the test ends.
    The panels are recorded instead of opened, so they take no keys.
    """
    shown: list[tuple[str, str]] = []

    def _record(_tui: object, title: str, body: str, _next_key: object) -> None:
        shown.append((title, strip_ansi(body)))

    monkeypatch.setattr(base, "show_panel", _record)
    return shown
