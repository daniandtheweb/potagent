"""Shared test helpers for Potagent TUI tests."""

from __future__ import annotations


def keys_from_text(text: str) -> list[tuple[str, str]]:
    """Convert literal text into simulated key-reader char events."""
    return [("char", ch) for ch in text]
