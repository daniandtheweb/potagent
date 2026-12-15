"""Shared test helpers for Potagent TUI tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.ui.ansi import strip_ansi

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def keys_from_text(text: str) -> list[tuple[str, str]]:
    """Convert literal text into simulated key-reader char events."""
    return [("char", ch) for ch in text]


def record_panels(tui: InlineTUI) -> list[tuple[str, str]]:
    """
    The (title, plain body) of every info panel the TUI shows from now on.
    The panels are recorded instead of opened, so they take no keys.
    """
    shown: list[tuple[str, str]] = []

    def _record(title: str, body: str, _next_key: object) -> None:
        shown.append((title, strip_ansi(body)))

    tui._show_panel = _record  # type: ignore[method-assign,assignment]
    return shown
