"""Tests for potagent.providers.llamacpp.thinking capability and request helpers."""

from __future__ import annotations

from potagent.config import Config
from potagent.providers.llamacpp.thinking import (
    build_thinking_extra_body,
    merge_thinking_defaults,
    parse_thinking_caps,
    resolve_effective_preserve,
)
from potagent.providers.types import ModelInfo, ThinkingCaps


def test_parse_thinking_caps_and_merge_defaults() -> None:
    qwen4_props = {
        "chat_template_caps": {
            "supports_preserve_reasoning": True,
            "supports_reasoning_effort": True,
            "reasoning_effort_levels": ["low", "high", "xhigh"],
            "reasoning_effort_rejected": ["minimal", "medium", "max"],
        },
        "chat_template": "{%- if enable_thinking %}<think>{%- endif %}",
    }
    caps = parse_thinking_caps(qwen4_props)
    assert caps.known is True
    assert caps.supports_thinking is True
    assert caps.supports_reasoning_effort is True
    assert caps.supports_preserve_reasoning is True
    assert caps.effort_levels == ("low", "high", "xhigh")
    assert caps.effort_rejected == ("minimal", "medium", "max")

    model_info = ModelInfo(
        id="Qwen4-35B-A3B",
        default_chat_template_kwargs={
            "enable_thinking": True,
            "reasoning_effort": "high",
            "preserve_thinking": True,
        },
    )
    merged = merge_thinking_defaults(caps, model_info)
    assert merged.default_enabled is True
    assert merged.default_effort == "high"
    assert merged.default_preserve is True

    # Non-thinking template -> supports_thinking is False.
    plain_props = {
        "chat_template_caps": {
            "supports_preserve_reasoning": False,
            "supports_reasoning_effort": False,
            "reasoning_effort_levels": [],
        },
        "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
    }
    plain_caps = parse_thinking_caps(plain_props)
    assert plain_caps.known is True
    assert plain_caps.supports_thinking is False
    assert plain_caps.supports_reasoning_effort is False
    assert plain_caps.supports_preserve_reasoning is False

    # Toggle-only thinking template (supports enable_thinking without effort/preserve).
    toggle_props = {
        "chat_template_caps": {
            "supports_preserve_reasoning": False,
            "supports_reasoning_effort": False,
            "reasoning_effort_levels": [],
        },
        "chat_template": "{% if enable_thinking %}<think>{% endif %}",
    }
    toggle_caps = parse_thinking_caps(toggle_props)
    assert toggle_caps.known is True
    assert toggle_caps.supports_thinking is True
    assert toggle_caps.supports_reasoning_effort is False
    assert toggle_caps.supports_preserve_reasoning is False
    assert toggle_caps.effort_levels == ()

    # Legacy/minimal /props without caps or chat_template remains unknown.
    assert parse_thinking_caps({"total_slots": 1}) == ThinkingCaps()


def test_thinking_extra_body_and_preserve_respect_server_caps() -> None:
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

    # Unset preserve_thinking inherits server default_preserve=True.
    cfg_default = Config(thinking_effort="medium")
    assert resolve_effective_preserve(cfg_default, qwen_caps) is True
    # Rejected effort ("medium") is omitted cleanly rather than triggering 400.
    assert build_thinking_extra_body(cfg_default, caps=qwen_caps) is None

    # Explicit preserve_thinking=False overrides server default=True.
    cfg_override = Config(thinking_effort="xhigh", preserve_thinking=False)
    assert resolve_effective_preserve(cfg_override, qwen_caps) is False
    assert build_thinking_extra_body(cfg_override, caps=qwen_caps) == {
        "reasoning_effort": "xhigh",
        "chat_template_kwargs": {
            "reasoning_effort": "xhigh",
            "preserve_thinking": False,
            "preserve_reasoning": False,
        },
    }

    # Unsupported preserve or non-thinking model omits incompatible kwargs.
    no_pres_caps = ThinkingCaps(
        known=True,
        supports_thinking=True,
        supports_reasoning_effort=False,
        supports_preserve_reasoning=False,
    )
    cfg_pres = Config(thinking_enabled=True, preserve_thinking=True)
    assert resolve_effective_preserve(cfg_pres, no_pres_caps) is False
    assert build_thinking_extra_body(cfg_pres, caps=no_pres_caps) == {
        "chat_template_kwargs": {"enable_thinking": True}
    }

    plain_caps = ThinkingCaps(known=True, supports_thinking=False)
    assert resolve_effective_preserve(cfg_override, plain_caps) is False
    assert build_thinking_extra_body(cfg_override, caps=plain_caps) is None
