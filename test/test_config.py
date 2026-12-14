"""Tests for potagent.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from potagent.config import (
    DEFAULT_AGENTS_MD,
    DEFAULT_CONFIG_TOML,
    Config,
    ensure_config_files,
    load_config,
)
from potagent.paths import resolve_paths
from potagent.providers.llamacpp.thinking import build_thinking_extra_body


def test_config_precedence(tmp_path: Path) -> None:
    ws = tmp_path / "work"
    ws.mkdir()
    home = tmp_path / "home"
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(home)})
    paths.config_dir.mkdir(parents=True)

    paths.config_file.write_text(
        'server_url = "http://global:8080/"\n'
        'model = "global-model"\n'
        "temperature = 0.7\n",
        encoding="utf-8",
    )
    paths.project_config_file.write_text(
        '[potagent]\nmodel = "project-model"\nmax_tokens = 512\n',
        encoding="utf-8",
    )

    env = {
        "POTAGENT_URL": "http://env:9090/",
        "POTAGENT_MODEL": "env-model",
    }
    cfg = load_config(
        paths=paths,
        overrides={"model": "cli-model", "temperature": None},
        env=env,
    )

    assert cfg.server_url == "http://env:9090"
    assert cfg.model == "cli-model"
    assert cfg.temperature == 0.7
    assert cfg.max_tokens == 512


def test_default_server_url(tmp_path: Path) -> None:
    paths = resolve_paths(
        workspace=tmp_path,
        env={"POTAGENT_HOME": str(tmp_path / "home")},
    )
    cfg = load_config(paths=paths, env={})
    assert cfg.server_url == "http://127.0.0.1:9931"


def test_ensure_config_files_seeds_and_refreshes_backups(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    home = tmp_path / "pota_home"
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(home)})

    ensure_config_files(paths)
    assert paths.config_file.read_text(encoding="utf-8") == DEFAULT_CONFIG_TOML
    assert paths.agents_file.read_text(encoding="utf-8") == DEFAULT_AGENTS_MD
    assert paths.config_backup_file.read_text(encoding="utf-8") == DEFAULT_CONFIG_TOML
    assert paths.agents_backup_file.read_text(encoding="utf-8") == DEFAULT_AGENTS_MD

    paths.config_file.write_text('[server]\nmodel = "custom"\n', encoding="utf-8")
    paths.agents_file.write_text("Custom instructions\n", encoding="utf-8")
    paths.config_backup_file.unlink()
    paths.agents_backup_file.write_text("corrupted", encoding="utf-8")

    ensure_config_files(paths)
    assert paths.config_file.read_text(encoding="utf-8") == (
        '[server]\nmodel = "custom"\n'
    )
    assert paths.agents_file.read_text(encoding="utf-8") == "Custom instructions\n"
    assert paths.config_backup_file.read_text(encoding="utf-8") == DEFAULT_CONFIG_TOML
    assert paths.agents_backup_file.read_text(encoding="utf-8") == DEFAULT_AGENTS_MD


def test_nested_sections_thinking_and_ui_config(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / "home"
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(home)})
    paths.config_dir.mkdir(parents=True)
    paths.config_file.write_text(
        "\n".join(
            [
                "[server]",
                'url = "http://127.0.0.1:9999"',
                'model = "qwen-coder"',
                "",
                "[agent]",
                "enable_tools = false",
                "max_steps = 8",
                'agents_file = "custom_agents.md"',
                "",
                "[thinking]",
                "enabled = true",
                'effort = "high"',
                "preserve = true",
                "show = false",
                "",
                "[ui]",
                "collapse_thinking = true",
                "collapse_tools = true",
                "show_turn_stats = false",
            ]
        ),
        encoding="utf-8",
    )

    cfg_default = Config()
    assert cfg_default.show_turn_stats is True

    cfg = load_config(paths=paths, env={})
    assert cfg.server_url == "http://127.0.0.1:9999"
    assert cfg.model == "qwen-coder"
    assert cfg.enable_tools is False
    assert not hasattr(cfg, "max_agent_steps")
    assert cfg.agents_file == paths.config_dir / "custom_agents.md"
    assert cfg.thinking_enabled is True
    assert cfg.thinking_effort == "high"
    assert cfg.preserve_thinking is True
    assert cfg.show_reasoning is False
    assert cfg.collapse_thinking is True
    assert cfg.collapse_tools is True
    assert cfg.show_turn_stats is False

    body = build_thinking_extra_body(cfg)
    assert body == {
        "reasoning_effort": "high",
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "high",
            "preserve_thinking": True,
            "preserve_reasoning": True,
        },
    }

    # Env override to disable thinking omits effort/preserve kwargs.
    cfg_off = load_config(
        paths=paths,
        env={"POTAGENT_HOME": str(home), "POTAGENT_THINKING": "off"},
    )
    assert cfg_off.thinking_enabled is False
    assert build_thinking_extra_body(cfg_off) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_env_thinking_reset_url_fallback_and_validation_errors(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / "home"
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(home)})
    paths.config_dir.mkdir(parents=True)
    paths.config_file.write_text(
        "[thinking]\nenabled = true\npreserve = true\n",
        encoding="utf-8",
    )

    cfg_reset = load_config(
        paths=paths,
        env={
            "POTAGENT_THINKING": "default",
            "POTAGENT_PRESERVE_THINKING": "unset",
            "LLAMA_SERVER_URL": "http://127.0.0.1:8081/",
        },
    )
    assert cfg_reset.thinking_enabled is None
    assert cfg_reset.preserve_thinking is None
    assert cfg_reset.server_url == "http://127.0.0.1:8081"

    cfg_precedence = load_config(
        paths=paths,
        env={
            "LLAMA_SERVER_URL": "http://fallback:8081",
            "POTAGENT_URL": "http://primary:9090/",
        },
    )
    assert cfg_precedence.server_url == "http://primary:9090"

    with pytest.raises(ValueError, match="Invalid boolean setting"):
        load_config(paths=paths, env={"POTAGENT_THINKING": "maybe"})

    with pytest.raises(ValueError, match="Invalid thinking effort"):
        load_config(paths=paths, env={"POTAGENT_THINKING_EFFORT": "turbo"})


def test_web_config_and_env_overrides(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    ws.mkdir()
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(home)})
    ensure_config_files(paths)

    cfg_default = load_config(paths=paths, env={})
    assert cfg_default.enable_web is True

    paths.config_file.write_text(
        "[web]\nenabled = false\n",
        encoding="utf-8",
    )
    cfg_file = load_config(paths=paths, env={})
    assert cfg_file.enable_web is False

    cfg_env = load_config(
        paths=paths,
        env={
            "POTAGENT_HOME": str(home),
            "POTAGENT_WEB": "on",
        },
    )
    assert cfg_env.enable_web is True

    cfg_cli = load_config(
        paths=paths,
        overrides={"enable_web": False},
        env={"POTAGENT_HOME": str(home), "POTAGENT_WEB": "on"},
    )
    assert cfg_cli.enable_web is False


def test_compaction_config_and_env_overrides(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    ws.mkdir()
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(home)})
    ensure_config_files(paths)

    cfg_default = load_config(paths=paths, env={})
    assert cfg_default.auto_compact is True
    assert cfg_default.compact_threshold == 0.80

    paths.config_file.write_text(
        "[agent]\nauto_compact = false\ncompact_threshold = 0.70\n",
        encoding="utf-8",
    )
    cfg_file = load_config(paths=paths, env={})
    assert cfg_file.auto_compact is False
    assert cfg_file.compact_threshold == 0.70

    cfg_env = load_config(
        paths=paths,
        env={
            "POTAGENT_HOME": str(home),
            "POTAGENT_AUTO_COMPACT": "on",
            "POTAGENT_COMPACT_THRESHOLD": "1.50",
        },
    )
    assert cfg_env.auto_compact is True
    assert cfg_env.compact_threshold == 0.98

    cfg_cli = load_config(
        paths=paths,
        overrides={"auto_compact": False, "compact_threshold": 0.10},
        env={"POTAGENT_HOME": str(home), "POTAGENT_AUTO_COMPACT": "on"},
    )
    assert cfg_cli.auto_compact is False
    assert cfg_cli.compact_threshold == 0.30


def test_read_only_config_and_env_overrides(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    ws.mkdir()
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(home)})
    ensure_config_files(paths)

    cfg_default = load_config(paths=paths, env={})
    assert cfg_default.read_only is False

    paths.config_file.write_text("[agent]\nread_only = true\n", encoding="utf-8")
    assert load_config(paths=paths, env={}).read_only is True

    cfg_env_off = load_config(
        paths=paths,
        env={"POTAGENT_HOME": str(home), "POTAGENT_READ_ONLY": "off"},
    )
    assert cfg_env_off.read_only is False

    cfg_cli = load_config(
        paths=paths,
        overrides={"read_only": True},
        env={"POTAGENT_HOME": str(home), "POTAGENT_READ_ONLY": "off"},
    )
    assert cfg_cli.read_only is True
