"""Tests for slash command registry and interactive completions."""

from __future__ import annotations

from potagent.providers.types import ModelInfo, ThinkingCaps
from potagent.tui.completions import CompletionMenu, get_completions
from potagent.ui.ansi import (
    display_width,
    strip_ansi,
)
from potagent.ui.footer import (
    CompletionItem,
    StatusBar,
    render_command_menu,
    render_prompt_box,
    render_status_bar,
)
from potagent.ui.prompt import PromptBuffer


def test_completion_menu_starts_afresh_when_the_text_changes() -> None:
    items = get_completions("/t", models=[], router_mode=False)
    assert len(items) >= 3
    menu = CompletionMenu()
    menu.follow("/t")
    menu.move(1, len(items))
    menu.move(1, len(items))
    assert menu.selected(items) == 2
    menu.move(-3, len(items))
    assert menu.selected(items) == len(items) - 1

    # The same text keeps the highlight and the dismissal...
    menu.dismissed = True
    menu.follow("/t")
    assert menu.dismissed
    assert menu.selected(items) == len(items) - 1
    # ...and a shorter list keeps it on the last item.
    assert menu.selected(items[:2]) == 1

    # New text starts afresh.
    menu.follow("/th")
    assert not menu.dismissed
    assert menu.selected(items) == 0


def test_slash_completions_and_prompt_preview() -> None:
    models = [
        ModelInfo(id="model-a", status="loaded", n_ctx=32768),
        ModelInfo(id="ggml-org/gemma-3-4b-it-GGUF:Q4_K_M", status="unloaded"),
    ]
    all_router = get_completions("/", models=models, router_mode=True)
    assert [c.insert_text for c in all_router][:3] == ["/model", "/unload", "/tools"]
    assert "/models" not in [c.insert_text for c in all_router]

    all_single = get_completions("/", models=models, router_mode=False)
    assert "/unload" not in [c.insert_text for c in all_single]

    mo = get_completions("/mo", models=models, router_mode=True)
    assert [c.insert_text for c in mo] == ["/model"]

    co = get_completions("/co", models=models, router_mode=True)
    assert [c.insert_text for c in co] == ["/config", "/compact", "/context"]

    arg_matches = get_completions("/model gem", models=models, router_mode=True)
    assert [c.insert_text for c in arg_matches] == [
        "/model ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
    ]
    labeled = get_completions(
        "/model ",
        models=models,
        router_mode=True,
        server_label="llama-server (router)",
    )
    assert [c.detail for c in labeled] == [
        "llama-server (router) [loaded | ctx 32,768]",
        "llama-server (router) [unloaded]",
    ]
    assert get_completions("/model gem", models=models, router_mode=False) == []

    status = StatusBar(model_section="model-a [router]")

    def _footer(
        buf: PromptBuffer, items: list[CompletionItem], selected: int, ghost: str = ""
    ) -> tuple[list[str], int, int]:
        # Stacked as draw_footer does: menu, prompt box, status bar
        menu = render_command_menu(items, selected, width=70)
        box, box_row, col = render_prompt_box(buf, width=70, ghost_text=ghost)
        lines = [*menu, *box, *render_status_bar(status, width=70)]
        return lines, len(menu) + box_row, col

    buf = PromptBuffer()
    buf.insert("/m")
    lines, c_row, c_col = _footer(buf, mo, 0, "odel")
    assert c_row == 2
    assert c_col == 5  # right after "/m" inside "│ /m"
    assert "/model [id|#]" in strip_ansi(lines[0])
    assert "╭" in strip_ansi(lines[1])
    assert "/model" in strip_ansi(lines[2])  # ghost text rendered
    assert "╰" in strip_ansi(lines[3])
    assert "/models" not in "\n".join(strip_ansi(ln) for ln in lines)
    for line in lines:
        assert display_width(line) <= 70

    buf_co = PromptBuffer()
    buf_co.insert("/co")
    co_lines, co_row, _ = _footer(buf_co, co, 1)
    assert co_row == len(co) + 1
    assert "/config" in strip_ansi(co_lines[0])
    assert "/compact" in strip_ansi(co_lines[1])
    assert "/context" in strip_ansi(co_lines[2])
    assert "╭" in strip_ansi(co_lines[3])
    assert "╰" in strip_ansi(co_lines[5])
    assert "model-a [router]" in strip_ansi(co_lines[-1])


def test_thinking_completions_adapt_to_server_caps() -> None:
    models = [ModelInfo(id="Qwen4-35B-A3B", status="loaded", n_ctx=262144)]
    qwen_caps = ThinkingCaps(
        known=True,
        supports_thinking=True,
        supports_reasoning_effort=True,
        supports_preserve_reasoning=True,
        effort_levels=("low", "high", "xhigh"),
        effort_rejected=("minimal", "medium", "max"),
        default_enabled=True,
        default_effort="high",
        default_preserve=True,
    )

    sub_items = get_completions(
        "/thinking ",
        models=models,
        router_mode=True,
        thinking_caps=qwen_caps,
    )
    assert [c.label for c in sub_items] == [
        "on",
        "off",
        "effort (low|high|xhigh)",
        "preserve",
        "default",
    ]
    assert "server default" in sub_items[0].detail

    eff_items = get_completions(
        "/thinking effort ",
        models=models,
        router_mode=True,
        thinking_caps=qwen_caps,
    )
    assert [c.label for c in eff_items] == ["low", "high", "xhigh", "default"]
    assert all(c.label != "medium" for c in eff_items)
    assert "server default" in eff_items[1].detail

    shorthand = get_completions(
        "/thinking xh",
        models=models,
        router_mode=True,
        thinking_caps=qwen_caps,
    )
    assert [c.insert_text for c in shorthand] == ["/thinking xhigh"]

    pres_items = get_completions(
        "/thinking preserve ",
        models=models,
        router_mode=True,
        thinking_caps=qwen_caps,
    )
    assert [c.label for c in pres_items] == ["on", "off", "default"]
    assert "server default" in pres_items[0].detail

    # Toggle-only thinking model omits effort & preserve completions.
    toggle_caps = ThinkingCaps(
        known=True,
        supports_thinking=True,
        supports_reasoning_effort=False,
        supports_preserve_reasoning=False,
    )
    toggle_subs = get_completions(
        "/thinking ",
        models=models,
        router_mode=False,
        thinking_caps=toggle_caps,
    )
    assert [c.label for c in toggle_subs] == ["on", "off", "default"]
    assert (
        get_completions(
            "/thinking effort ",
            models=models,
            router_mode=False,
            thinking_caps=toggle_caps,
        )
        == []
    )
    assert (
        get_completions(
            "/thinking preserve ",
            models=models,
            router_mode=False,
            thinking_caps=toggle_caps,
        )
        == []
    )

    # Non-thinking model marks /thinking unsupported and hides subcommands.
    plain_caps = ThinkingCaps(known=True, supports_thinking=False)
    top_plain = get_completions(
        "/th",
        models=models,
        router_mode=False,
        thinking_caps=plain_caps,
    )
    assert len(top_plain) == 1
    assert "Not supported by active model" in top_plain[0].detail
    assert (
        get_completions(
            "/thinking ",
            models=models,
            router_mode=False,
            thinking_caps=plain_caps,
        )
        == []
    )

    # /tools and /readonly completions work too.
    assert [
        c.insert_text
        for c in get_completions("/tools ", models=models, router_mode=False)
    ] == ["/tools on", "/tools off"]
    assert [
        c.insert_text for c in get_completions("/re", models=models, router_mode=False)
    ] == ["/readonly", "/resume"]
    assert [
        c.insert_text
        for c in get_completions("/readonly ", models=models, router_mode=False)
    ] == ["/readonly on", "/readonly off"]
