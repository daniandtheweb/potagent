"""Finding the text an edit replaces, forgiving the mistakes models often make."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

# Typographic characters models often write as ASCII, or the other way
# round. Each maps to one character, so offsets in the mapped text stay valid.
_ASCII = str.maketrans(
    {
        **dict.fromkeys([0x2018, 0x2019, 0x201A, 0x201B], "'"),
        **dict.fromkeys([0x201C, 0x201D, 0x201E, 0x201F], '"'),
        # Hyphens, figure dash, en and em dashes, horizontal bar, minus sign
        **dict.fromkeys([0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212], "-"),
        # No-break space, the sized spaces, narrow and ideographic spaces
        **dict.fromkeys([0x00A0, *range(0x2002, 0x200B), 0x202F, 0x205F, 0x3000], " "),
    }
)

# read_file shows each line as "12: text"; an empty line as "12: "
_LINE_NUMBER = re.compile(r"(\d+):(?: |$)")

HINT_LINES = 12
HINT_LINE_CHARS = 200
# Shorter new text is too likely to be in the file by chance
MIN_APPLIED_CHARS = 20


@dataclass(frozen=True)
class Found:
    """Where old_string is in the text, and what it took to find it.

    spans are the non-overlapping matches as (start, end) offsets. notes say
    how the text was found when it wasn't an exact match. new_string is the
    replacement to use, without line numbers when old_string had them.
    """

    spans: list[tuple[int, int]]
    notes: list[str]
    new_string: str


def _occurrences(text: str, search: str) -> list[tuple[int, int]]:
    """Every non-overlapping occurrence of search in text."""
    spans = []
    start = text.find(search)
    while start != -1:
        spans.append((start, start + len(search)))
        start = text.find(search, start + len(search))
    return spans


def _strip_line_ends(text: str) -> tuple[str, list[int], list[int]]:
    """The text without trailing whitespace on any line, and where its lines start.

    Returns the stripped text, then the start of each line in it and in the
    original, so an offset can be mapped back.
    """
    stripped_starts, starts = [], []
    lines = []
    stripped_at = at = 0
    for line in text.split("\n"):
        stripped_starts.append(stripped_at)
        starts.append(at)
        lines.append(line.rstrip())
        stripped_at += len(lines[-1]) + 1
        at += len(line) + 1
    return "\n".join(lines), stripped_starts, starts


def _find_ignoring_line_ends(text: str, search: str) -> list[tuple[int, int]]:
    """Matches of search in text when trailing whitespace on each line is ignored."""
    stripped, stripped_starts, starts = _strip_line_ends(text)
    search = "\n".join(line.rstrip() for line in search.split("\n"))

    def to_original(offset: int) -> int:
        line = bisect.bisect_right(stripped_starts, offset) - 1
        return starts[line] + offset - stripped_starts[line]

    return [
        (to_original(start), to_original(end))
        for start, end in _occurrences(stripped, search)
    ]


def _find_in_tiers(text: str, search: str) -> tuple[list[tuple[int, int]], list[str]]:
    """Matches of search, trying exact text first and then more forgiving ways."""
    spans = _occurrences(text, search)
    if spans:
        return spans, []
    ascii_text, ascii_search = text.translate(_ASCII), search.translate(_ASCII)
    spans = _occurrences(ascii_text, ascii_search)
    if spans:
        return spans, ["ignoring typographic quotes, dashes and spaces"]
    spans = _find_ignoring_line_ends(ascii_text, ascii_search)
    if spans:
        return spans, ["ignoring trailing whitespace"]
    return [], []


def strip_line_numbers(text: str) -> str | None:
    """The text without read_file's "12: " prefixes, or None if it doesn't have them.

    Every line needs one, numbered one after another, so text that merely
    starts with a number is left alone.
    """
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    found = [_LINE_NUMBER.match(line) for line in lines]
    if not found or None in found:
        return None
    first = int(found[0].group(1))
    if any(int(m.group(1)) != first + i for i, m in enumerate(found)):
        return None
    stripped = [line[m.end() :] for line, m in zip(lines, found, strict=True)]
    return "\n".join(stripped) + ("\n" if text.endswith("\n") else "")


def find(text: str, old_string: str, new_string: str) -> Found | None:
    """Where old_string is in text, or None when it isn't there in any form.

    text has "\n" line endings. old_string is tried as written, then with
    typographic characters as ASCII, then ignoring trailing whitespace. If
    none matches and every line has a read_file line number, the same is
    tried without them, and they're removed from new_string too.
    """
    spans, notes = _find_in_tiers(text, old_string)
    if spans:
        return Found(spans, notes, new_string)
    stripped = strip_line_numbers(old_string)
    if stripped is None or not stripped:
        return None
    spans, notes = _find_in_tiers(text, stripped)
    if not spans:
        return None
    new_stripped = strip_line_numbers(new_string)
    return Found(
        spans,
        ["without the read_file line numbers", *notes],
        new_string if new_stripped is None else new_stripped,
    )


def _hint_key(line: str) -> str:
    """The line compared loosely: typographic characters as ASCII, spaces collapsed."""
    return " ".join(line.translate(_ASCII).split())


def miss_hint(text: str, old_string: str, new_string: str) -> str | None:
    """A hint for an old_string that wasn't found, so a retry needs no new read_file.

    Says the edit may already be applied when new_string is in the file.
    Otherwise shows the lines that look most like old_string, numbered as
    read_file shows them: each line of old_string votes for where it would
    start, comparing lines loosely, and at least half must agree.
    """
    if len(new_string.strip()) >= MIN_APPLIED_CHARS and _hint_key(
        new_string
    ) in _hint_key(text):
        return "new_string is already in the file, so this edit may already be applied."

    old_string = strip_line_numbers(old_string) or old_string
    lines = text.split("\n")
    where: dict[str, list[int]] = {}
    for index, line in enumerate(lines):
        key = _hint_key(line)
        # Lines without letters or digits, like "}" or "", match too much
        if any(ch.isalnum() for ch in key):
            where.setdefault(key, []).append(index)

    votes: dict[int, int] = {}
    voters = 0
    search = old_string.split("\n")
    for offset, line in enumerate(search):
        key = _hint_key(line)
        if not any(ch.isalnum() for ch in key):
            continue
        voters += 1
        for index in where.get(key, []):
            votes[index - offset] = votes.get(index - offset, 0) + 1
    if not votes:
        return None
    start = max(votes, key=lambda s: votes[s])
    if votes[start] * 2 < voters:
        return None

    # Show only the span between the first and last lines that agree
    agreeing = [
        start + offset
        for offset, line in enumerate(search)
        if 0 <= start + offset < len(lines)
        and _hint_key(line)
        and _hint_key(lines[start + offset]) == _hint_key(line)
    ]
    first = agreeing[0]
    last = min(agreeing[-1], first + HINT_LINES - 1)
    shown = []
    for index in range(first, last + 1):
        line = lines[index]
        if len(line) > HINT_LINE_CHARS:
            line = line[:HINT_LINE_CHARS] + " [...]"
        shown.append(f"{index + 1}: {line}")
    return "The closest lines in the file:\n" + "\n".join(shown)
