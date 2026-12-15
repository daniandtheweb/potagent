"""The prompt being edited: its text and cursor, image chips, wrapping and history."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from potagent.images import image_label
from potagent.ui.ansi import (
    EMOJI_SELECTOR,
    iter_cells,
)

PROMPT_TAB_WIDTH = 4

# An attached image sits in the prompt text as one private-use character
# (plane 16, which no keyboard or font produces), so the cursor, Backspace
# and word wrapping all treat "[Image #1]" as a single object.
_IMAGE_CHIP_BASE = 0x100000
_IMAGE_CHIP_LAST = 0x10FFFD


def image_chip(number: int) -> str:
    """The prompt character that stands for attached image number."""
    if not 0 < number <= _IMAGE_CHIP_LAST - _IMAGE_CHIP_BASE:
        raise ValueError(f"Image number out of range: {number}")
    return chr(_IMAGE_CHIP_BASE + number)


def _is_image_chip(ch: str) -> bool:
    return _IMAGE_CHIP_BASE <= ord(ch) <= _IMAGE_CHIP_LAST


def split_image_chips(text: str) -> list[str | int]:
    """Prompt text cut at its image chips: runs of text and image numbers."""
    parts: list[str | int] = []
    run: list[str] = []
    for ch in text:
        if not _is_image_chip(ch):
            run.append(ch)
            continue
        if run:
            parts.append("".join(run))
            run = []
        parts.append(ord(ch) - _IMAGE_CHIP_BASE)
    if run:
        parts.append("".join(run))
    return parts


def expand_image_chips(text: str) -> str:
    """Prompt text with each image chip written out as its label."""
    return "".join(
        part if isinstance(part, str) else image_label(part)
        for part in split_image_chips(text)
    )


def _cell_widths(text: str) -> list[int]:
    """Width of each prompt character; a tab is a fixed block of cells.

    A fixed width (not tab stops) keeps wrapping, the cursor column and the
    rendered row in agreement without tracking the column of every tab. An
    image chip is as wide as its label.
    """
    widths: list[int] = []
    for ch, width in iter_cells(text):
        if ch == "\t":
            widths.append(PROMPT_TAB_WIDTH)
        elif _is_image_chip(ch):
            widths.append(len(image_label(ord(ch) - _IMAGE_CHIP_BASE)))
        else:
            widths.append(width)
    return widths


def sanitize_prompt_text(value: str) -> str:
    """Normalize text entering the prompt so every character has a known width.

    Line endings become LF and tabs are kept (they are sent to the model as
    typed and drawn as a fixed-width gap); other control characters such as
    ESC, NUL or BEL from a paste are dropped. So are the characters that
    stand for image chips: only an attached image may put one in the prompt.
    """
    clean = value.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(
        ch
        for ch in clean
        if ch in "\n\t"
        or not (ord(ch) < 32 or 0x7F <= ord(ch) <= 0x9F or _is_image_chip(ch))
    )


@dataclass
class PromptBuffer:
    """Editable multiline prompt buffer with cursor and history browsing."""

    text: str = ""
    cursor: int = 0
    # The history entry shown while browsing, None while editing
    history_index: int | None = None
    _saved_draft: str = ""

    def _replace(self, start: int, end: int, new: str) -> None:
        """Put new in place of text[start:end], with the cursor after it."""
        self.text = self.text[:start] + new + self.text[end:]
        self.cursor = start + len(new)
        # Any edit leaves the history entry being browsed
        self.history_index = None

    def set_text(self, text: str) -> None:
        """Replace the whole prompt, with the cursor at its end.

        The text must already be prompt text: sanitized, with image chips
        only where images were attached. Outside text goes through
        sanitize_prompt_text first.
        """
        self._replace(0, len(self.text), text)

    def insert(self, value: str) -> None:
        self._replace(self.cursor, self.cursor, sanitize_prompt_text(value))

    def insert_image(self, number: int) -> None:
        """Put the chip of an attached image at the cursor."""
        self._replace(self.cursor, self.cursor, image_chip(number))

    def backspace(self) -> None:
        if self.cursor > 0:
            self._replace(self.cursor - 1, self.cursor, "")

    def delete(self) -> None:
        if self.cursor < len(self.text):
            self._replace(self.cursor, self.cursor + 1, "")

    def move_left(self) -> None:
        if self.cursor > 0:
            self.cursor -= 1

    def move_right(self) -> None:
        if self.cursor < len(self.text):
            self.cursor += 1

    def move_home(self) -> None:
        line_start = self.text.rfind("\n", 0, self.cursor) + 1
        self.cursor = line_start

    def move_end(self) -> None:
        line_end = self.text.find("\n", self.cursor)
        self.cursor = len(self.text) if line_end == -1 else line_end

    def clear(self) -> None:
        self._replace(0, len(self.text), "")

    def delete_word(self) -> None:
        if self.cursor <= 0:
            return
        idx = self.cursor
        while idx > 0 and self.text[idx - 1].isspace():
            idx -= 1
        while idx > 0 and not self.text[idx - 1].isspace():
            idx -= 1
        self._replace(idx, self.cursor, "")

    def _show_entry(self, text: str) -> None:
        # Not an edit: browsing goes on from the entry shown
        self.text = text
        self.cursor = len(text)

    def history_prev(self, count: int, entry: Callable[[int], str]) -> None:
        """Show the history entry before the one shown, the newest at first.

        entry(index) gives entry index of count, oldest first. It is asked
        only for the entries shown, so the history can be built as needed.
        """
        if count <= 0:
            return
        if self.history_index is None:
            self._saved_draft = self.text
            self.history_index = count - 1
        else:
            self.history_index = max(0, min(self.history_index, count) - 1)
        self._show_entry(entry(self.history_index))

    def history_next(self, count: int, entry: Callable[[int], str]) -> None:
        """Show the history entry after the one shown, then the draft again."""
        if self.history_index is None:
            return
        if self.history_index < count - 1:
            self.history_index += 1
            self._show_entry(entry(self.history_index))
        else:
            self.history_index = None
            self._show_entry(self._saved_draft)

    def wrap_lines(self, max_width: int) -> tuple[list[str], int, int]:
        """Wrap text at word boundaries and return (rows, cursor_row, cursor_col)."""
        limit = max(1, max_width)
        rows: list[str] = []
        cursor_row = 0
        cursor_col = 0
        line_start = 0
        for line in self.text.split("\n"):
            breaks = _wrap_line(line, limit)
            for idx, (start, end) in enumerate(breaks):
                # The cursor at the end of a row belongs to the next one,
                # unless the row is the last of its line.
                pos = self.cursor - line_start
                last = idx == len(breaks) - 1
                if start <= pos < end or (last and pos == end):
                    cursor_row = len(rows)
                    cursor_col = sum(_cell_widths(line[start:pos]))
                rows.append(line[start:end])
            line_start += len(line) + 1
        return rows, cursor_row, cursor_col


def _wrap_line(line: str, limit: int) -> list[tuple[int, int]]:
    """Where one prompt line breaks into rows, as (start, end) indexes.

    A row breaks after its last space, or anywhere in a word too long for
    a row of its own, but never between an emoji and the selector that
    widens it. Every character stays on a row, so each cursor position has
    a cell of its own.
    """
    widths = _cell_widths(line)
    rows: list[tuple[int, int]] = []
    start = 0
    width = 0
    after_space: int | None = None
    for idx, (ch, ch_width) in enumerate(zip(line, widths, strict=True)):
        if idx > start and ch == EMOJI_SELECTOR:
            # Its cell was made room for with the character before it.
            width += ch_width
            continue
        joined = line[idx + 1 : idx + 2] == EMOJI_SELECTOR
        fit = ch_width + (widths[idx + 1] if joined else 0)
        if width + fit > limit and idx > start:
            if ch == " " and not joined:
                # A space reaching past a full row hangs off its end, in the
                # column the prompt box keeps free for the cursor, so the
                # next word starts flush left.
                rows.append((start, idx + 1))
                start, width, after_space = idx + 1, 0, None
                continue
            end = after_space if after_space is not None else idx
            rows.append((start, end))
            start, width, after_space = end, sum(widths[end:idx]), None
            if width + fit > limit and idx > start:
                # The word carried over is still too long with a wide character.
                rows.append((start, idx))
                start, width = idx, 0
        width += ch_width
        if ch.isspace() and not joined:
            after_space = idx + 1
    rows.append((start, len(line)))
    return rows
