"""The borders of the rounded boxes drawn in the chat and the footer."""

from __future__ import annotations

from potagent.ui.ansi import DIM, GRAY, RESET, display_width


def box_top(
    title: str,
    box_w: int,
    *,
    label: str = "",
    pad_left: int = 0,
    use_color: bool,
) -> str:
    """
    The top border of a box box_w cells wide: the title (already styled) on
    the left and the label, such as a notice or a scroll range, dimmed on the
    right. pad_left spaces come before the border.
    """
    border_c = GRAY if use_color else ""
    dim_c = DIM if use_color else ""
    rst = RESET if use_color else ""
    head = f"{' ' * pad_left}{border_c}╭─{rst}{title}{border_c}"
    title_w = display_width(title)
    if label:
        fill = max(0, box_w - 4 - title_w - display_width(label))
        return f"{head}{'─' * fill}{rst}{dim_c}{label}{rst}{border_c}─╮{rst}"
    fill = max(0, box_w - 3 - title_w)
    return f"{head}{'─' * fill}╮{rst}"


def box_bottom(box_w: int, *, pad_left: int = 0, use_color: bool) -> str:
    """The plain bottom border of a box box_w cells wide."""
    border_c = GRAY if use_color else ""
    rst = RESET if use_color else ""
    return f"{' ' * pad_left}{border_c}╰{'─' * (box_w - 2)}╯{rst}"
