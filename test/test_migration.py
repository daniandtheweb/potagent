"""Tests for one-shot config migrations."""

from __future__ import annotations

from pathlib import Path

from potagent.migration import _LEGACY_DEFAULT_AGENTS_MD, run_migrations
from potagent.paths import resolve_paths


def test_migration_keeps_customized_agents_md(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(tmp_path / "home")})
    paths.config_dir.mkdir(parents=True)
    custom = _LEGACY_DEFAULT_AGENTS_MD + "- Always answer in Italian.\n"
    paths.agents_file.write_text(custom, encoding="utf-8")

    run_migrations(paths)

    assert paths.agents_file.read_text(encoding="utf-8") == custom
    assert not paths.agents_backup_file.exists()
    assert (paths.config_dir / ".migrated-prompt-v2").is_file()


def test_migration_archives_untouched_default(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(tmp_path / "home")})
    paths.config_dir.mkdir(parents=True)
    paths.agents_file.write_text(_LEGACY_DEFAULT_AGENTS_MD, encoding="utf-8")
    paths.agents_backup_file.write_text("stale backup\n", encoding="utf-8")

    run_migrations(paths)

    assert not paths.agents_file.exists()
    assert (
        paths.agents_backup_file.read_text(encoding="utf-8")
        == _LEGACY_DEFAULT_AGENTS_MD
    )
    assert (paths.config_dir / ".migrated-prompt-v2").is_file()


def test_migration_fresh_dir_without_agents_md(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(tmp_path / "home")})

    run_migrations(paths)

    assert not paths.agents_backup_file.exists()
    assert (paths.config_dir / ".migrated-prompt-v2").is_file()


def test_migration_skips_non_file_agents_path(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(tmp_path / "home")})
    paths.agents_file.mkdir(parents=True)

    run_migrations(paths)

    assert paths.agents_file.is_dir()
    assert not paths.agents_backup_file.exists()
    assert (paths.config_dir / ".migrated-prompt-v2").is_file()


def test_migration_is_one_shot(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(tmp_path / "home")})
    run_migrations(paths)

    # A later seeded-looking AGENTS.md must survive: the migration already ran.
    paths.agents_file.write_text(_LEGACY_DEFAULT_AGENTS_MD, encoding="utf-8")
    run_migrations(paths)
    assert paths.agents_file.read_text(encoding="utf-8") == _LEGACY_DEFAULT_AGENTS_MD
