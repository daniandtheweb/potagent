"""Tests for Potagent zero-dependency ANSI Markdown renderer."""

from __future__ import annotations

from potagent.ui.ansi import (
    BOLD,
    BOLD_ITALIC,
    CYAN,
    GREEN,
    ITALIC,
    RESET,
    STRIKE,
    YELLOW,
    display_width,
    strip_ansi,
)
from potagent.ui.markdown import (
    CodeBlock,
    ProseBlock,
    TableBlock,
    parse_markdown_blocks,
    render_inline_markdown,
    render_prose_lines,
    render_table_lines,
)


def test_markdown_inline_styles_and_code_protection() -> None:
    src = (
        "Use `my_var` and `**not bold**`, plus **bold**, *italic*, "
        "_word_, ***both***, ~~old~~, and [docs](https://example.com)."
    )
    styled = render_prose_lines(src, use_color=True)
    assert len(styled) == 1
    line = styled[0]
    assert f"{YELLOW}my_var" in line
    assert f"{YELLOW}**not bold**" in line
    assert f"{BOLD}bold" in line
    assert f"{ITALIC}italic" in line
    assert f"{ITALIC}word" in line
    assert f"{BOLD_ITALIC}both" in line
    assert f"{STRIKE}old" in line
    assert "docs" in line and CYAN in line

    plain = render_prose_lines(src, use_color=False)
    assert plain == [
        "Use my_var and **not bold**, plus bold, italic, "
        "word, both, old, and docs (https://example.com)."
    ]


def test_markdown_blocks_headings_lists_quotes_and_fences() -> None:
    src = "\n".join(
        [
            "# Title with `code`",
            "",
            "> A quoted line",
            "---",
            "* **First** item",
            "  - Nested item",
            "1. Numbered item",
            "```python",
            "def f():",
            "    return **raw**",
            "```",
        ]
    )
    blocks = parse_markdown_blocks(src)
    assert len(blocks) == 2
    assert isinstance(blocks[0], ProseBlock)
    assert blocks[1] == CodeBlock(lang="python", code="def f():\n    return **raw**")

    plain = render_prose_lines(blocks[0].text, use_color=False)
    assert plain == [
        "Title with code",
        "",
        "│ A quoted line",
        "────────────────────────",
        "• First item",
        "  • Nested item",
        "1. Numbered item",
    ]

    colored = render_prose_lines(blocks[0].text, use_color=True)
    assert CYAN in colored[0] and BOLD in colored[0]
    assert "**First**" not in strip_ansi(colored[4])
    assert strip_ansi(colored[4]) == "• First item"
    assert "**raw**" in blocks[1].code


def test_markdown_unclosed_streaming_fence() -> None:
    src = "Here is code:\n```rust\nlet x = 1;"
    blocks = parse_markdown_blocks(src)
    assert blocks == [
        ProseBlock("Here is code:"),
        CodeBlock(lang="rust", code="let x = 1;"),
    ]


def test_parse_markdown_blocks_indented_and_single_line_inline_backticks() -> None:
    src = "\n".join(
        [
            "Try ```inline_code``` in prose.",
            "  ```python",
            "  x = 1",
            "  y = 2",
            "  ```",
            "After block.",
        ]
    )
    blocks = parse_markdown_blocks(src)
    assert blocks == [
        ProseBlock("Try ```inline_code``` in prose."),
        CodeBlock(lang="python", code="x = 1\ny = 2"),
        ProseBlock("After block."),
    ]


def test_parse_and_render_gfm_table_wide_and_narrow() -> None:
    src = "\n".join(
        [
            "Features Included",
            "",
            "| Section | What It Tests |",
            "|---------|--------------|",
            "| Counter | Click handlers, state management, button interactions |",
            "| Form | Input validation, required fields, "
            "form submission with preventDefault() |",
            "| Progress Bar | CSS transitions, dynamic style updates |",
            "| Event Output | Timestamped logging panel, alert() dialogs |",
        ]
    )
    blocks = parse_markdown_blocks(src)
    assert len(blocks) == 2
    assert blocks[0] == ProseBlock("Features Included\n")
    table = blocks[1]
    assert isinstance(table, TableBlock)
    assert table.headers == ("Section", "What It Tests")
    assert table.alignments == ("left", "left")
    assert len(table.rows) == 4

    wide = render_table_lines(table, max_width=100, use_color=False)
    assert wide[0].startswith("╭") and wide[0].endswith("╮")
    assert wide[2].startswith("├") and wide[2].endswith("┤")
    assert wide[-1].startswith("╰") and wide[-1].endswith("╯")
    assert len({len(ln) for ln in wide}) == 1
    assert any("Progress Bar" in ln and "CSS transitions" in ln for ln in wide)

    narrow = render_table_lines(table, max_width=55, use_color=False)
    assert all(len(ln) <= 55 for ln in narrow)
    assert len({len(ln) for ln in narrow}) == 1
    assert any("Progress Bar" in ln for ln in narrow)
    assert any("preventDefault()" in ln for ln in narrow)


def test_table_alignment_inline_styles_and_fenced_table() -> None:
    src = "\n".join(
        [
            "| **Item** `id` | Align | Count |",
            "|:--------------|:-----:|------:|",
            r"| `a \| b` | mid | 42 |",
            "| very long **bold sentence** wrapping across lines | c | 7 |",
            "",
            "```markdown",
            "| Not | A Table |",
            "|-----|---------|",
            "| a   | b       |",
            "```",
        ]
    )
    blocks = parse_markdown_blocks(src)
    assert isinstance(blocks[0], TableBlock)
    table = blocks[0]
    assert table.alignments == ("left", "center", "right")
    assert table.rows[0] == ("`a | b`", "mid", "42")
    assert isinstance(blocks[-1], CodeBlock)

    plain = render_table_lines(table, max_width=44, use_color=False)
    assert all(len(ln) <= 44 for ln in plain)
    assert any("    42 │" in ln for ln in plain)

    colored = render_table_lines(table, max_width=44, use_color=True)
    # Wrapped bold cell lines keep SGR closed cleanly on split lines.
    bold_lines = [ln for ln in colored if "bold" in strip_ansi(ln)]
    assert bold_lines
    assert any(BOLD in ln for ln in bold_lines)
    assert all(ln.count("\033[0m") >= 1 for ln in bold_lines)


def test_inline_emphasis_wrapping_code_spans_and_links() -> None:
    bold_code = render_inline_markdown("**`word`**", use_color=True)
    assert strip_ansi(bold_code) == "word"
    assert BOLD in bold_code and YELLOW in bold_code
    assert bold_code.endswith(RESET)
    assert "**" not in bold_code
    assert render_inline_markdown("**`word`**", use_color=False) == "word"

    mixed = render_inline_markdown("**prefix `code` suffix**", use_color=True)
    assert strip_ansi(mixed) == "prefix code suffix"
    assert "**" not in mixed
    assert f"{YELLOW}code{RESET}{BOLD} suffix{RESET}" in mixed
    assert (
        render_inline_markdown("**prefix `code` suffix**", use_color=False)
        == "prefix code suffix"
    )

    italic_code = render_inline_markdown("*`word`*", use_color=True)
    assert strip_ansi(italic_code) == "word"
    assert ITALIC in italic_code and YELLOW in italic_code
    assert "*" not in italic_code

    bold_italic_code = render_inline_markdown("***`word`***", use_color=True)
    assert strip_ansi(bold_italic_code) == "word"
    assert BOLD_ITALIC in bold_italic_code and YELLOW in bold_italic_code
    assert "*" not in bold_italic_code

    strike_code = render_inline_markdown("~~`word`~~", use_color=True)
    assert strip_ansi(strike_code) == "word"
    assert STRIKE in strike_code and YELLOW in strike_code
    assert "~~" not in strike_code

    under_code = render_inline_markdown("_`word`_", use_color=True)
    assert strip_ansi(under_code) == "word"
    assert ITALIC in under_code and YELLOW in under_code
    assert "_" not in under_code

    code_link = render_inline_markdown("[`code`](https://example.com)", use_color=True)
    assert strip_ansi(code_link) == "code (https://example.com)"
    assert YELLOW in code_link and CYAN in code_link

    bold_link = render_inline_markdown(
        "**[docs](https://example.com) tail**", use_color=True
    )
    assert strip_ansi(bold_link) == "docs (https://example.com) tail"
    assert "**" not in bold_link
    assert f"{BOLD} tail{RESET}" in bold_link


def test_inline_nested_emphasis_multibacktick_and_arithmetic() -> None:
    bold_then_italic = render_inline_markdown("**bold *italic* bold**", use_color=True)
    assert strip_ansi(bold_then_italic) == "bold italic bold"
    assert "*" not in bold_then_italic
    assert f"{ITALIC}italic{RESET}{BOLD} bold{RESET}" in bold_then_italic

    italic_then_bold = render_inline_markdown(
        "*italic **bold** italic*", use_color=True
    )
    assert strip_ansi(italic_then_bold) == "italic bold italic"
    assert "*" not in italic_then_bold
    assert f"{BOLD}bold{RESET}{ITALIC} italic{RESET}" in italic_then_bold

    multibacktick = render_inline_markdown("**``a ` b``**", use_color=True)
    assert strip_ansi(multibacktick) == "a ` b"
    assert BOLD in multibacktick and YELLOW in multibacktick
    assert "**" not in multibacktick

    protected_stars = render_inline_markdown("`2 ** 3`", use_color=True)
    assert strip_ansi(protected_stars) == "2 ** 3"
    assert f"{YELLOW}2 ** 3{RESET}" == protected_stars

    assert render_inline_markdown("2 * 3 * 4", use_color=False) == "2 * 3 * 4"
    assert render_inline_markdown("2 ** 3 ** 4", use_color=False) == "2 ** 3 ** 4"


def test_inline_underscore_bold_escapes_and_link_url_protection() -> None:
    assert render_inline_markdown("__bold__ and ___both___", use_color=False) == (
        "bold and both"
    )
    bold_u = render_inline_markdown("__`code`__", use_color=True)
    assert strip_ansi(bold_u) == "code"
    assert BOLD in bold_u and YELLOW in bold_u and "__" not in bold_u

    nested_u = render_inline_markdown("__bold _italic_ bold__", use_color=True)
    assert strip_ansi(nested_u) == "bold italic bold"
    assert f"{ITALIC}italic{RESET}{BOLD} bold{RESET}" in nested_u

    outer_u = render_inline_markdown("_italic __bold__ italic_", use_color=True)
    assert strip_ansi(outer_u) == "italic bold italic"
    assert f"{BOLD}bold{RESET}{ITALIC} italic{RESET}" in outer_u

    assert (
        render_inline_markdown("foo__bar__baz snake_case_var", use_color=False)
        == "foo__bar__baz snake_case_var"
    )

    assert render_inline_markdown(r"foo\_bar", use_color=False) == "foo_bar"
    assert render_inline_markdown(r"\*not italic\*", use_color=False) == "*not italic*"
    assert render_inline_markdown(r"\`not code\`", use_color=False) == "`not code`"
    assert render_inline_markdown(r"\[opt\]", use_color=False) == "[opt]"
    escaped_bs = render_inline_markdown(r"\\*italic*", use_color=True)
    assert strip_ansi(escaped_bs) == r"\italic"
    assert f"\\{ITALIC}italic{RESET}" == escaped_bs
    assert (
        render_inline_markdown(r"`a\*b` `C:\Users\name`", use_color=False)
        == r"a\*b C:\Users\name"
    )

    url_underscores = render_inline_markdown(
        "[docs](https://example.com/foo_bar_baz)", use_color=True
    )
    assert strip_ansi(url_underscores) == "docs (https://example.com/foo_bar_baz)"
    assert "foo_bar_baz" in url_underscores

    bold_url_stars = render_inline_markdown(
        "**[glob](https://example.com/a*b*c) tail**", use_color=True
    )
    assert strip_ansi(bold_url_stars) == "glob (https://example.com/a*b*c) tail"
    assert "a*b*c" in bold_url_stars
    assert f"{BOLD} tail{RESET}" in bold_url_stars


def test_prose_task_lists_hanging_indents_and_nested_quotes() -> None:
    tasks = render_prose_lines("- [ ] todo\n- [x] done\n- [X] upper", use_color=True)
    assert [strip_ansi(ln) for ln in tasks] == ["☐ todo", "☑ done", "☑ upper"]
    assert GREEN in tasks[1] and GREEN in tasks[2]

    wrapped_bullet = render_prose_lines(
        "- alpha beta gamma delta", use_color=False, max_width=14
    )
    assert wrapped_bullet == [
        "• alpha beta",
        "  gamma delta",
    ]

    nested_bullet = render_prose_lines(
        "  - alpha beta gamma", use_color=False, max_width=14
    )
    assert nested_bullet == [
        "  • alpha beta",
        "    gamma",
    ]

    ordered = render_prose_lines(
        "12. alpha beta gamma delta", use_color=False, max_width=16
    )
    assert ordered == [
        "12. alpha beta",
        "    gamma delta",
    ]

    wrapped_task = render_prose_lines(
        "- [x] finish formatting fixes", use_color=False, max_width=18
    )
    assert wrapped_task == [
        "☑ finish",
        "  formatting fixes",
    ]

    quote_wrap = render_prose_lines(
        "> alpha beta gamma delta", use_color=False, max_width=14
    )
    assert quote_wrap == [
        "│ alpha beta",
        "│ gamma delta",
    ]

    nested_quote = render_prose_lines(
        "> # Title\n> - nested bullet item wrapping\n> > deep quote",
        use_color=True,
        max_width=22,
    )
    plain_nested = [strip_ansi(ln) for ln in nested_quote]
    assert plain_nested[0] == "│ Title"
    assert CYAN in nested_quote[0] and BOLD in nested_quote[0]
    assert plain_nested[1] == "│ • nested bullet item"
    assert plain_nested[2] == "│   wrapping"
    assert plain_nested[3] == "│ │ deep quote"
    assert all(display_width(ln) <= 22 for ln in nested_quote)


def test_table_backtick_pipes_and_br_multiline_cells() -> None:
    src = "\n".join(
        [
            "| Type | Notes | Literal |",
            "|------|-------|---------|",
            "| `int | None` | first line<br>second line | ``a | b`` |",
            "| ok | one<br/>two | `<br>` |",
        ]
    )
    blocks = parse_markdown_blocks(src)
    assert len(blocks) == 1
    table = blocks[0]
    assert isinstance(table, TableBlock)
    assert table.rows[0] == ("`int | None`", "first line<br>second line", "``a | b``")
    assert table.rows[1] == ("ok", "one<br/>two", "`<br>`")

    plain = render_table_lines(table, max_width=80, use_color=False)
    assert any(
        "int | None" in ln and "first line" in ln and "a | b" in ln for ln in plain
    )
    assert any("second line" in ln for ln in plain)
    assert any("one" in ln and "<br>" in ln for ln in plain)
    assert any("two" in ln for ln in plain)
    assert len({display_width(ln) for ln in plain}) == 1
