"""Startup banner layout and formatting helpers."""

from __future__ import annotations

from collections.abc import Sequence

from potagent.ui.ansi import (
    BOLD,
    CYAN,
    DIM,
    GRAY,
    GREEN,
    RESET,
    YELLOW,
    display_width,
    pad_display,
)

_TERRACOTTA = "\033[38;5;173m"

DUOMO_VECCHIO_ART: tuple[str, ...] = (
    "   .-=======-.   ",
    "   |: n n n :|   ",
    "   | .  ^  . |   ",
    ".---[=======]---.",
    "| ' | /===\\ | ' |",
    "|   | |:::| |   |",
    "|___|_|:::|_|___|",
)

_KEYBIND_HINTS: tuple[tuple[str, str], ...] = (
    ("/", "commands"),
    ("tab", "complete"),
    ("esc", "interrupt"),
    ("ctrl+c x2", "quit"),
)


def render_duomo_vecchio_icon(*, use_color: bool = True) -> list[str]:
    """Render the Duomo Vecchio (La Rotonda) ASCII art icon."""
    if not use_color:
        return list(DUOMO_VECCHIO_ART)

    def _c(code: str, text: str) -> str:
        return f"{code}{text}{RESET}"

    t = _TERRACOTTA
    s = YELLOW
    g = GRAY
    wing = f"{_c(s, '|')} {_c(g, chr(39))} {_c(s, '|')}"
    return [
        f"   {_c(t, '.-=======-.')}   ",
        f"   {_c(s, '|')}{_c(g, ': n n n :')}{_c(s, '|')}   ",
        f"   {_c(s, '|')} .  ^  . {_c(s, '|')}   ",
        f"{_c(t, '.---')}[=======]{_c(t, '---.')}",
        f"{wing} /===\\ {wing}",
        f"{_c(s, '|   |')} |{_c(g, ':::')}| {_c(s, '|   |')}",
        f"{_c(s, '|___|')}_|{_c(g, ':::')}|_{_c(s, '|___|')}",
    ]


def _join_icon_and_header(
    icon: Sequence[str],
    header_lines: Sequence[str],
    *,
    gap: int = 2,
) -> list[str]:
    icon_width = max((display_width(line) for line in icon), default=0)
    pad = " " * gap
    blank_icon = " " * icon_width
    total_rows = max(len(icon), len(header_lines))
    icon_offset = (total_rows - len(icon)) // 2
    header_offset = (total_rows - len(header_lines)) // 2
    joined: list[str] = []
    for idx in range(total_rows):
        icon_idx = idx - icon_offset
        header_idx = idx - header_offset
        left = (
            pad_display(icon[icon_idx], icon_width)
            if 0 <= icon_idx < len(icon)
            else blank_icon
        )
        right = header_lines[header_idx] if 0 <= header_idx < len(header_lines) else ""
        joined.append(f"{left}{pad}{right}" if right else left.rstrip())
    return joined


def render_banner(
    *,
    version: str,
    server_url: str,
    server_label: str,
    icon: Sequence[str] | None = None,
    use_color: bool = True,
) -> list[str]:
    """Render a compact, colored startup banner with optional side icon."""

    def _c(code: str, text: str) -> str:
        return f"{code}{text}{RESET}" if use_color else text

    sep = _c(GRAY, " · ")
    brand_line = (
        f"{_c(f'{BOLD}{CYAN}', 'Potagent')} "
        f"{_c(GRAY, f'v{version}')}{sep}"
        f"{_c(DIM, 'Private Open Tiny Agent')}"
    )
    server_line = f"{_c(GREEN, '●')} {server_url}{sep}{_c(CYAN, server_label)}"
    hints_line = sep.join(
        f"{_c(CYAN, key)} {_c(DIM, label)}" for key, label in _KEYBIND_HINTS
    )
    header_lines = [brand_line, server_line, hints_line]

    lines = _join_icon_and_header(list(icon), header_lines) if icon else header_lines
    return [*lines, ""]
