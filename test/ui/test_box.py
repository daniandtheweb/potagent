"""Tests for the shared box borders."""

from __future__ import annotations

from potagent.ui.ansi import CYAN, DIM, GRAY, RESET, display_width
from potagent.ui.box import box_bottom, box_top


def test_box_top_fills_the_width_with_and_without_a_label() -> None:
    assert box_top(" Title ", 20, use_color=False) == "╭─ Title ──────────╮"
    assert box_top(" Title ", 20, label=" 3-9/40 ", use_color=False) == (
        "╭─ Title ─ 3-9/40 ─╮"
    )
    assert box_top(" Title ", 20, pad_left=2, use_color=False) == (
        "  ╭─ Title ──────────╮"
    )


def test_box_top_measures_a_styled_title_by_what_shows() -> None:
    top = box_top(f"{CYAN} Title {RESET}", 20, label=" note ", use_color=True)
    assert top == (
        f"{GRAY}╭─{RESET}{CYAN} Title {RESET}{GRAY}───{RESET}"
        f"{DIM} note {RESET}{GRAY}─╮{RESET}"
    )
    assert display_width(top) == 20


def test_box_top_never_fills_below_zero() -> None:
    assert box_top(" A long title ", 10, use_color=False) == "╭─ A long title ╮"


def test_box_bottom() -> None:
    assert box_bottom(6, use_color=False) == "╰────╯"
    assert box_bottom(6, pad_left=1, use_color=True) == f" {GRAY}╰────╯{RESET}"


def test_box_bottom_shows_a_hint_only_when_it_fits() -> None:
    assert box_bottom(12, hint=" Esc ", use_color=False) == "╰─ Esc ────╯"
    styled = box_bottom(12, hint=" Esc ", use_color=True)
    assert styled == f"{GRAY}╰─{RESET}{DIM} Esc {RESET}{GRAY}────╯{RESET}"
    assert display_width(styled) == 12
    assert box_bottom(8, hint=" Esc close ", use_color=False) == "╰──────╯"
