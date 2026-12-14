"""llama.cpp /props thinking capabilities, preset defaults, and request overrides."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from potagent.providers.types import ModelInfo, ThinkingCaps

if TYPE_CHECKING:
    from potagent.config import Config

_THINKING_TEMPLATE_MARKERS: tuple[str, ...] = (
    "enable_thinking",
    "reasoning_content",
    "reasoning_effort",
    "reasoning_strength",
    "preserve_thinking",
    "clear_thinking",
    "<think",
    "</think>",
    "<|thought",
    "<thought>",
    "<|channel>thought",
)
_PRESERVE_TEMPLATE_MARKERS: tuple[str, ...] = (
    "preserve_thinking",
    "clear_thinking",
    "truncate_history_thinking",
    "drop_thinking",
)


def parse_chat_template_kwargs(args: Any) -> dict[str, Any]:
    """Extract --chat-template-kwargs JSON from llama-server status args."""
    if not isinstance(args, list):
        return {}
    str_args = [a for a in args if isinstance(a, str)]
    raw_json: str | None = None
    for idx, tok in enumerate(str_args):
        if tok == "--chat-template-kwargs" and idx + 1 < len(str_args):
            raw_json = str_args[idx + 1]
        elif tok.startswith("--chat-template-kwargs="):
            raw_json = tok.split("=", 1)[1]
    if not raw_json:
        return {}
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _parse_str_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    for item in raw:
        val = str(item).strip().lower()
        if val and val not in out:
            out.append(val)
    return tuple(out)


def parse_thinking_caps(data: Mapping[str, Any]) -> ThinkingCaps:
    """Parse thinking capability metadata from a llama-server /props response."""
    caps_raw = data.get("chat_template_caps")
    caps = caps_raw if isinstance(caps_raw, Mapping) else {}
    tmpl_parts = [
        str(data.get(key))
        for key in ("chat_template", "chat_template_tool_use")
        if isinstance(data.get(key), str)
    ]
    tmpl = "\n".join(tmpl_parts)

    has_caps = bool(caps)
    has_tmpl = bool(tmpl.strip())
    known = has_caps or has_tmpl
    if not known:
        return ThinkingCaps()

    effort_levels = _parse_str_tuple(caps.get("reasoning_effort_levels"))
    effort_rejected = _parse_str_tuple(caps.get("reasoning_effort_rejected"))

    raw_eff_sup = caps.get("supports_reasoning_effort")
    supports_reasoning_effort: bool | None
    if isinstance(raw_eff_sup, bool):
        supports_reasoning_effort = True if effort_levels else raw_eff_sup
    elif effort_levels:
        supports_reasoning_effort = True
    else:
        supports_reasoning_effort = None

    raw_pres_sup = caps.get("supports_preserve_reasoning")
    supports_preserve_reasoning: bool | None
    if isinstance(raw_pres_sup, bool):
        supports_preserve_reasoning = raw_pres_sup
    elif has_tmpl and any(m in tmpl for m in _PRESERVE_TEMPLATE_MARKERS):
        supports_preserve_reasoning = True
    else:
        supports_preserve_reasoning = None

    supports_thinking: bool | None = None
    for key in ("supports_thinking", "supports_enable_thinking"):
        val = caps.get(key)
        if isinstance(val, bool):
            supports_thinking = val
            break
    if supports_thinking is None:
        if (
            supports_reasoning_effort is True
            or supports_preserve_reasoning is True
            or bool(effort_levels)
        ):
            supports_thinking = True
        elif has_tmpl:
            supports_thinking = any(m in tmpl for m in _THINKING_TEMPLATE_MARKERS)

    return ThinkingCaps(
        known=known,
        supports_thinking=supports_thinking,
        supports_reasoning_effort=supports_reasoning_effort,
        supports_preserve_reasoning=supports_preserve_reasoning,
        effort_levels=effort_levels,
        effort_rejected=effort_rejected,
    )


def merge_thinking_defaults(
    caps: ThinkingCaps,
    model_info: ModelInfo | None,
) -> ThinkingCaps:
    """Merge server preset --chat-template-kwargs defaults into ThinkingCaps."""
    if model_info is None or not model_info.default_chat_template_kwargs:
        return caps

    kw = model_info.default_chat_template_kwargs
    default_enabled = (
        kw["enable_thinking"]
        if isinstance(kw.get("enable_thinking"), bool)
        else caps.default_enabled
    )

    default_effort = caps.default_effort
    for key in ("reasoning_effort", "reasoning_strength"):
        raw_eff = kw.get(key)
        if isinstance(raw_eff, str) and raw_eff.strip():
            default_effort = raw_eff.strip().lower()
            break

    default_preserve = caps.default_preserve
    for key in ("preserve_thinking", "preserve_reasoning"):
        raw_pres = kw.get(key)
        if isinstance(raw_pres, bool):
            default_preserve = raw_pres
            break
    else:
        raw_clear = kw.get("clear_thinking")
        if isinstance(raw_clear, bool):
            default_preserve = not raw_clear

    return replace(
        caps,
        default_enabled=default_enabled,
        default_effort=default_effort,
        default_preserve=default_preserve,
    )


def resolve_effective_preserve(
    cfg: Config,
    caps: ThinkingCaps | None = None,
) -> bool:
    """Resolve effective preserve-thinking behavior combining config and server caps."""
    if cfg.thinking_enabled is False:
        return False
    if caps is not None and (
        caps.supports_thinking is False or caps.supports_preserve_reasoning is False
    ):
        return False
    if cfg.preserve_thinking is not None:
        return cfg.preserve_thinking
    if caps is not None and caps.default_preserve is not None:
        return caps.default_preserve
    return False


def build_thinking_extra_body(
    cfg: Config,
    caps: ThinkingCaps | None = None,
) -> dict[str, Any] | None:
    """Build llama-server request body overrides from thinking settings and caps."""
    if caps is not None and caps.supports_thinking is False:
        return None

    chat_kwargs: dict[str, Any] = {}
    extra: dict[str, Any] = {}

    if cfg.thinking_enabled is not None:
        chat_kwargs["enable_thinking"] = cfg.thinking_enabled

    if cfg.thinking_effort and cfg.thinking_enabled is not False:
        effort_ok = caps is None or (
            caps.supports_reasoning_effort is not False
            and cfg.thinking_effort not in caps.effort_rejected
            and (not caps.effort_levels or cfg.thinking_effort in caps.effort_levels)
        )
        if effort_ok:
            extra["reasoning_effort"] = cfg.thinking_effort
            chat_kwargs["reasoning_effort"] = cfg.thinking_effort

    if cfg.preserve_thinking is not None and cfg.thinking_enabled is not False:
        preserve_ok = caps is None or caps.supports_preserve_reasoning is not False
        if preserve_ok:
            chat_kwargs["preserve_thinking"] = cfg.preserve_thinking
            chat_kwargs["preserve_reasoning"] = cfg.preserve_thinking

    if chat_kwargs:
        extra["chat_template_kwargs"] = chat_kwargs
    return extra or None
