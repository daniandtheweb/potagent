"""Tests for streaming partial-JSON argument formatting."""

from __future__ import annotations

from potagent.tools.formatting import (
    format_tool_args_lines,
    format_tool_args_preview,
)


def test_format_tool_args_partial_json_live_streaming() -> None:
    partial_write = (
        '{"path": "demo.py", "content": "def greet():\\n    return \\"hi\\"\\'
    )
    lines = format_tool_args_lines(partial_write)
    assert lines == [
        "path: demo.py",
        "content:",
        "  def greet():",
        '      return "hi"',
    ]
    assert format_tool_args_lines('{"content": "abc\\u00') == ["content: abc"]

    partial_nested = (
        '{"todos": [{"content": "Step 1: inspect files", "status": "done"}, '
        '{"content": "Step 2: implement live parser", "status": "in_pr'
    )
    nested_lines = format_tool_args_lines(partial_nested)
    assert nested_lines[0] == "todos:"
    assert any('"Step 1: inspect files"' in ln for ln in nested_lines)
    assert any('"in_pr"' in ln for ln in nested_lines)

    assert format_tool_args_lines('{"count": 12') == ["count: 12"]
    assert format_tool_args_lines('{"flag": tr') == ["flag: tr"]
    assert format_tool_args_lines('{"offset": -') == ["offset: -"]
    assert format_tool_args_lines("{") == ["…"]
    assert format_tool_args_lines("hello raw") == ["hello raw"]

    prev = format_tool_args_preview(
        '{"path": "a.py", "content": "line 1\\nline 2', max_len=60
    )
    assert prev == 'path="a.py", content="line 1 line 2"'


def test_format_tool_args_edge_cases_and_unicode_surrogates() -> None:
    assert format_tool_args_preview("") == ""
    assert format_tool_args_preview('{"path": "a.py", "start_line": 1}') == (
        'path="a.py", start_line=1'
    )
    assert format_tool_args_preview("[1, 2, 3]") == "[1, 2, 3]"
    assert format_tool_args_preview('{"k": "' + ("x" * 60) + '"}', max_len=30).endswith(
        "…"
    )
    assert format_tool_args_preview("raw unparsed text", max_len=10) == "raw unpar…"

    assert format_tool_args_lines("") == ["(no arguments)"]
    assert format_tool_args_lines("{}") == ["(no arguments)"]
    assert format_tool_args_lines('{"path": "a.py", "start_line": 1}') == [
        "path: a.py",
        "start_line: 1",
    ]
    assert format_tool_args_lines('{"content": "line1\\nline2"}') == [
        "content:",
        "  line1",
        "  line2",
    ]
    assert format_tool_args_lines('{"partial": ') == ["partial:"]
    assert format_tool_args_lines("not json") == ["not json"]
    assert format_tool_args_lines("[1, 2]") == ["[", "  1,", "  2", "]"]
    assert format_tool_args_lines('{"emoji": "\\uD83D\\uDE00"}') == ["emoji: 😀"]
    assert format_tool_args_lines('{"emoji": "\\uD83D\\uDE') == ["emoji: "]


def test_format_tool_args_survive_lone_surrogates_and_deep_nesting() -> None:
    esc = chr(92) + "u"
    high, low = esc + "d83d", esc + "de00"

    for raw in (
        '{"a":"' + high + '"}',
        '{"a":"' + high + "X",
        '{"a":"' + low + " x",
        '{"' + high + '":[["' + high + '"]]}',
    ):
        rendered = "\n".join(format_tool_args_lines(raw))
        rendered += format_tool_args_preview(raw)
        rendered.encode("utf-8")  # must not raise
        assert chr(0xFFFD) in rendered

    # A proper surrogate pair still decodes to the real character.
    paired = '{"a":"' + high + low + '"}'
    assert format_tool_args_lines(paired) == ["a: " + chr(0x1F600)]

    # Runaway nesting falls back to the raw text instead of recursing.
    for raw in ("[" * 600, '{"a":' * 600, "[" * 100_000 + "]" * 100_000):
        assert format_tool_args_lines(raw) == [raw]
        assert format_tool_args_preview(raw, max_len=20) == raw[:19] + "…"

    # Ordinary nesting is unaffected.
    assert format_tool_args_lines('{"a": {"b": [1, {"c": [2]}]}}') == [
        'a: {"b": [1, {"c": [2]}]}'
    ]
    assert format_tool_args_lines('{"a": [[1, [2') == ["a: [[1, [2]]]"]
