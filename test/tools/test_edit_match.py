"""Tests for finding the text an edit replaces."""

from __future__ import annotations

from potagent.tools.files.edit_match import find, miss_hint, strip_line_numbers

LQ, RQ = chr(0x2018), chr(0x2019)
EM_DASH, NBSP = chr(0x2014), chr(0xA0)


def replaced(text: str, old: str, new: str) -> str:
    """The text with the first match replaced, as edit_file will do it."""
    found = find(text, old, new)
    assert found is not None
    start, end = found.spans[0]
    return text[:start] + found.new_string + text[end:]


def test_exact_match() -> None:
    found = find("a = 1\nb = 2\na = 1\n", "a = 1", "x")
    assert found is not None
    assert found.spans == [(0, 5), (12, 17)]
    assert found.notes == []
    assert find("abc", "abd", "x") is None


def test_overlapping_occurrences_count_once() -> None:
    found = find("aaaa", "aa", "b")
    assert found is not None
    assert found.spans == [(0, 2), (2, 4)]


def test_typographic_characters() -> None:
    text = f"msg = {LQ}hello{RQ} {EM_DASH} done{NBSP}now\n"
    found = find(text, "msg = 'hello' - done now", "x")
    assert found is not None
    assert found.notes == ["ignoring typographic quotes, dashes and spaces"]
    # The span covers the original characters, so they are all replaced
    assert replaced(text, "msg = 'hello' - done now", "x") == "x\n"


def test_trailing_whitespace() -> None:
    text = "def f():  \n    msg = 1\t\n    return msg\n"
    old = "    msg = 1\n    return"
    found = find(text, old, "    msg = 2\n    return")
    assert found is not None
    assert found.notes == ["ignoring trailing whitespace"]
    assert replaced(text, old, "    msg = 2\n    return") == (
        "def f():  \n    msg = 2\n    return msg\n"
    )
    # Whitespace in old_string that the file doesn't have
    assert replaced("a\nb\n", "a   \nb", "x") == "x\n"


def test_trailing_whitespace_with_typographic_characters() -> None:
    text = f"say({LQ}hi{RQ})  \nend\n"
    assert replaced(text, "say('hi')\nend", "done") == "done\n"


def test_exact_match_wins_over_forgiving_ones() -> None:
    # The forgiving tier would also find the second line; exact is enough
    found = find(f"x = 'a'\nx = {LQ}a{RQ}\n", "x = 'a'", "y")
    assert found is not None
    assert found.spans == [(0, 7)]


def test_indentation_still_has_to_match() -> None:
    assert find("    if x:\n        go()\n", "if x:\n    go()", "x") is None


def test_line_numbers_from_read_file() -> None:
    text = "a = 1\nb = 2\nc = 3\n"
    found = find(text, "2: b = 2\n3: c = 3", "2: b = 20\n3: c = 30")
    assert found is not None
    assert found.notes == ["without the read_file line numbers"]
    assert found.new_string == "b = 20\nc = 30"
    assert found.spans == [(6, 17)]
    # new_string without numbers is kept as it is
    found = find(text, "2: b = 2", "b = 20")
    assert found is not None
    assert found.new_string == "b = 20"


def test_line_numbers_with_other_differences() -> None:
    text = "a = 1   \nb = 2\n"
    found = find(text, "1: a = 1\n2: b = 2", "1: a\n2: b")
    assert found is not None
    assert found.notes == [
        "without the read_file line numbers",
        "ignoring trailing whitespace",
    ]


def test_strip_line_numbers() -> None:
    assert strip_line_numbers("4: a\n5: \n6:\n7: b\n") == "a\n\n\nb\n"
    # Not one after another, a line without a number, or no space
    assert strip_line_numbers("4: a\n6: b") is None
    assert strip_line_numbers("4: a\nb") is None
    assert strip_line_numbers("4:a") is None
    assert strip_line_numbers("") is None


def test_text_that_starts_with_a_number_is_matched_as_written() -> None:
    text = "1: one\n2: two\n"
    assert replaced(text, "1: one", "1: uno") == "1: uno\n2: two\n"


def test_hint_already_applied() -> None:
    text = "def total(items):\n    return sum(i.price for i in items)\n"
    hint = miss_hint(
        text, "return sum(items)", "    return sum(i.price for i in items)"
    )
    assert hint == (
        "new_string is already in the file, so this edit may already be applied."
    )


def test_hint_shows_the_closest_lines_numbered() -> None:
    text = "class A:\n    def f(self):\n        return 1\n\n    # end\n"
    hint = miss_hint(text, "def f(self):\n    return 1\n\n# end", "x")
    assert hint == (
        "The closest lines in the file:\n"
        "2:     def f(self):\n"
        "3:         return 1\n"
        "4: \n"
        "5:     # end"
    )


def test_hint_needs_half_the_lines_to_agree() -> None:
    text = "alpha()\nbeta()\ngamma()\n"
    assert miss_hint(text, "alpha()\nother()\nthird()", "x") is None
    assert miss_hint(text, "alpha()\nbeta()\nthird()", "x") is not None
    assert miss_hint(text, "nothing here", "x") is None


def test_hint_ignores_line_numbers_and_cuts_long_lines() -> None:
    long = "x = '" + "y" * 300 + "'"
    hint = miss_hint(f"start\n{long}\nend\n", f"1: start\n2: {long}\n3: other", "x")
    assert hint is not None
    lines = hint.splitlines()
    assert lines[1] == "1: start"
    assert lines[2] == "2: " + long[:200] + " [...]"


def test_hint_shows_at_most_twelve_lines() -> None:
    text = "".join(f"line {i}\n" for i in range(30))
    old = "".join(f"line {i}\n" for i in range(5, 25)) + "changed"
    hint = miss_hint(text, old, "x")
    assert hint is not None
    lines = hint.splitlines()
    assert len(lines) == 13
    assert lines[1] == "6: line 5"
    assert lines[-1] == "17: line 16"
