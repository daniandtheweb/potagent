"""Configuration loading, defaults/backup creation, and thinking options."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from potagent.paths import AppPaths, resolve_paths

VALID_THINKING_EFFORTS: tuple[str, ...] = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

DEFAULT_AGENTS_MD = """# Potagent Agent Instructions

You are Potagent, a concise, accurate coding and workspace assistant.

- Use the provided tools when you need to inspect files, modify code, or run \
commands inside the active workspace.
- Keep edits minimal, idiomatic, and verified with tests when applicable.
- For multi-step tasks, use `todo_write` to track a live checklist, marking \
the active step `in_progress` and completed steps `done` as you work.
- Cite only directly observed file paths, symbols, and command outputs.
"""

DEFAULT_CONFIG_TOML = """# Potagent default configuration reference
# Reference backups (config.toml.bak, AGENTS.md.bak) are refreshed on each run.

[server]
url = "http://127.0.0.1:9931"
# model = "your-model-id"
# api_key = ""
timeout = 300.0

[agent]
enable_tools = true
read_only = false
auto_compact = true
compact_threshold = 0.80
# system_prompt = ""
# agents_file = "AGENTS.md"

[thinking]
# enabled = true        # omit = server default; true/false toggles thinking
# effort = "high"       # model-dependent effort level (read from llama-server)
# preserve = true       # omit = server default; retain reasoning in history
show = true             # render thinking blocks in the UI

[ui]
collapse_thinking = false
collapse_tools = false
show_turn_stats = true

[web]
enabled = true
"""

_TOML_SECTIONS: dict[str, dict[str, str]] = {
    "server": {
        "url": "server_url",
        "server_url": "server_url",
        "model": "model",
        "api_key": "api_key",
        "timeout": "timeout",
    },
    "agent": {
        "enable_tools": "enable_tools",
        "read_only": "read_only",
        "auto_compact": "auto_compact",
        "compact_threshold": "compact_threshold",
        "system_prompt": "system_prompt",
        "agents_file": "agents_file",
    },
    "thinking": {
        "enabled": "thinking_enabled",
        "thinking_enabled": "thinking_enabled",
        "effort": "thinking_effort",
        "thinking_effort": "thinking_effort",
        "preserve": "preserve_thinking",
        "preserve_thinking": "preserve_thinking",
        "show": "show_reasoning",
        "show_reasoning": "show_reasoning",
    },
    "ui": {
        "collapse_thinking": "collapse_thinking",
        "collapse_tools": "collapse_tools",
        "show_turn_stats": "show_turn_stats",
    },
    "web": {
        "enabled": "enable_web",
        "enable_web": "enable_web",
    },
}

_ENV_KEYS: tuple[tuple[str, str], ...] = (
    ("POTAGENT_API_KEY", "api_key"),
    ("POTAGENT_MODEL", "model"),
    ("POTAGENT_SYSTEM_PROMPT", "system_prompt"),
    ("POTAGENT_TEMPERATURE", "temperature"),
    ("POTAGENT_MAX_TOKENS", "max_tokens"),
    ("POTAGENT_TIMEOUT", "timeout"),
    ("POTAGENT_THINKING", "thinking_enabled"),
    ("POTAGENT_THINKING_EFFORT", "thinking_effort"),
    ("POTAGENT_PRESERVE_THINKING", "preserve_thinking"),
    ("POTAGENT_WEB", "enable_web"),
    ("POTAGENT_READ_ONLY", "read_only"),
    ("POTAGENT_AUTO_COMPACT", "auto_compact"),
    ("POTAGENT_COMPACT_THRESHOLD", "compact_threshold"),
)


@dataclass(slots=True)
class Config:
    """Runtime configuration for Potagent."""

    server_url: str = "http://127.0.0.1:9931"
    api_key: str | None = None
    model: str | None = None
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float = 300.0
    show_reasoning: bool = True
    thinking_enabled: bool | None = None
    thinking_effort: str | None = None
    preserve_thinking: bool | None = None
    collapse_thinking: bool = False
    collapse_tools: bool = False
    show_turn_stats: bool = True
    enable_tools: bool = True
    read_only: bool = False
    auto_compact: bool = True
    compact_threshold: float = 0.80
    enable_web: bool = True
    workspace: Path = field(default_factory=Path.cwd)
    config_dir: Path | None = None
    sessions_dir: Path | None = None
    agents_file: Path | None = None
    project_agents_file: Path | None = None


def ensure_config_files(paths: AppPaths) -> None:
    """Ensure config_dir exists, refresh .bak templates, and seed missing files."""
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    paths.config_backup_file.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
    paths.agents_backup_file.write_text(DEFAULT_AGENTS_MD, encoding="utf-8")
    if not paths.config_file.exists():
        paths.config_file.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
    if not paths.agents_file.exists():
        paths.agents_file.write_text(DEFAULT_AGENTS_MD, encoding="utf-8")


def _parse_bool_str(raw: str) -> bool | None:
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    if val in ("", "default", "none", "unset"):
        return None
    raise ValueError(f"Invalid boolean setting: {raw!r}")


def _normalize_effort(
    raw: Any,
    *,
    allowed: Sequence[str] | None = None,
) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val in ("", "default", "none", "unset"):
        return None
    valid_levels = tuple(allowed) if allowed is not None else VALID_THINKING_EFFORTS
    if val not in valid_levels:
        valid = ", ".join(valid_levels)
        raise ValueError(f"Invalid thinking effort {raw!r}; expected one of: {valid}")
    return val


def _coerce_optional_str(val: Any) -> str | None:
    raw = str(val)
    return raw or None


def _coerce_optional_stripped(val: Any) -> str | None:
    raw = str(val).strip()
    return raw or None


def _coerce_optional_bool(val: Any) -> bool | None:
    return _parse_bool_str(val) if isinstance(val, str) else bool(val)


def _coerce_threshold(val: Any) -> float:
    return max(0.30, min(0.98, float(val)))


_FIELD_COERCERS: dict[str, tuple[str, Callable[[Any], Any]]] = {
    "server_url": ("server_url", str),
    "url": ("server_url", str),
    "api_key": ("api_key", _coerce_optional_str),
    "model": ("model", _coerce_optional_stripped),
    "system_prompt": ("system_prompt", _coerce_optional_str),
    "temperature": ("temperature", float),
    "max_tokens": ("max_tokens", int),
    "timeout": ("timeout", float),
    "show_reasoning": ("show_reasoning", bool),
    "thinking_enabled": ("thinking_enabled", _coerce_optional_bool),
    "thinking_effort": ("thinking_effort", _normalize_effort),
    "preserve_thinking": ("preserve_thinking", _coerce_optional_bool),
    "collapse_thinking": ("collapse_thinking", bool),
    "collapse_tools": ("collapse_tools", bool),
    "show_turn_stats": ("show_turn_stats", bool),
    "enable_tools": ("enable_tools", bool),
    "compact_threshold": ("compact_threshold", _coerce_threshold),
}

_NON_NULL_BOOL_FIELDS: tuple[str, ...] = (
    "auto_compact",
    "enable_web",
    "read_only",
)


def _apply_agents_file(cfg: Config, raw: Any, base_dir: Path | None) -> None:
    raw_af = str(raw).strip()
    if not raw_af:
        return
    p = Path(raw_af).expanduser()
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    cfg.agents_file = p


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        data = tomllib.load(f)

    flat: dict[str, Any] = {}
    for key, val in data.items():
        if key in ("potagent", *_TOML_SECTIONS):
            continue
        flat[key] = val

    if isinstance(data.get("potagent"), dict):
        for key, val in data["potagent"].items():
            if key in _TOML_SECTIONS and isinstance(val, dict):
                continue
            flat[key] = val

    for sec_name, key_map in _TOML_SECTIONS.items():
        sec = data.get(sec_name)
        if not isinstance(sec, dict):
            continue
        for sec_k, target_k in key_map.items():
            if sec_k in sec:
                flat[target_k] = sec[sec_k]

    return flat


def _apply_mapping(
    cfg: Config,
    data: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> None:
    for key, (attr, coerce) in _FIELD_COERCERS.items():
        if (val := data.get(key)) is not None:
            setattr(cfg, attr, coerce(val))

    for key in _NON_NULL_BOOL_FIELDS:
        if (val := data.get(key)) is not None:
            parsed = _coerce_optional_bool(val)
            if parsed is not None:
                setattr(cfg, key, parsed)

    if (raw_af := data.get("agents_file")) is not None:
        _apply_agents_file(cfg, raw_af, base_dir)


def _read_env(environ: Mapping[str, str]) -> dict[str, Any]:
    env_map: dict[str, Any] = {}
    if url := environ.get("POTAGENT_URL") or environ.get("LLAMA_SERVER_URL"):
        env_map["server_url"] = url
    for env_key, cfg_key in _ENV_KEYS:
        if (val := environ.get(env_key)) is not None and val != "":
            env_map[cfg_key] = val
    return env_map


def load_config(
    paths: AppPaths | None = None,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Load configuration with precedence: defaults < global < project < env < CLI."""
    environ = os.environ if env is None else env
    resolved = paths or resolve_paths(env=environ)
    cfg = Config(
        workspace=resolved.workspace,
        config_dir=resolved.config_dir,
        sessions_dir=resolved.sessions_dir,
        agents_file=resolved.agents_file,
        project_agents_file=resolved.project_agents_file,
    )

    _apply_mapping(cfg, _read_toml(resolved.config_file), base_dir=resolved.config_dir)
    _apply_mapping(
        cfg, _read_toml(resolved.project_config_file), base_dir=resolved.workspace
    )
    _apply_mapping(cfg, _read_env(environ))

    if overrides:
        _apply_mapping(cfg, overrides)

    cfg.server_url = cfg.server_url.rstrip("/")
    return cfg
