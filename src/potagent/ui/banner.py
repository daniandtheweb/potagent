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
    display_width,
    pad_display,
)

_KEYBIND_HINTS: tuple[tuple[str, str], ...] = (
    ("/", "commands"),
    ("tab", "complete"),
    ("esc", "interrupt"),
    ("ctrl+c x2", "quit"),
)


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
    joined: list[str] = []
    for idx in range(total_rows):
        left = pad_display(icon[idx], icon_width) if idx < len(icon) else blank_icon
        right = header_lines[idx] if idx < len(header_lines) else ""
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
