"""Tests for workspace path, AppPaths, and git repository detection helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path

from potagent.paths import GitInfo, detect_git_info, resolve_paths


def test_resolve_paths_with_potagent_home(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    home = tmp_path / "pota_home"
    paths = resolve_paths(workspace=ws, env={"POTAGENT_HOME": str(home)})

    assert paths.workspace == ws.resolve()
    assert paths.config_dir == home / "config"
    assert paths.data_dir == home / "data"
    assert paths.config_file == home / "config" / "config.toml"
    assert paths.project_config_file == ws.resolve() / ".potagent.toml"


def test_resolve_paths_with_xdg(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_DATA_HOME": str(tmp_path / "dat"),
    }
    paths = resolve_paths(workspace=ws, env=env)

    assert paths.config_dir == tmp_path / "cfg" / "potagent"
    assert paths.data_dir == tmp_path / "dat" / "potagent"


def test_resolve_paths_cross_platform(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()

    linux_p = resolve_paths(workspace=ws, env={}, platform="linux")
    assert linux_p.config_dir == Path.home() / ".config" / "potagent"
    assert linux_p.config_backup_file == linux_p.config_dir / "config.toml.bak"
    assert linux_p.agents_backup_file == linux_p.config_dir / "AGENTS.md.bak"

    mac_p = resolve_paths(workspace=ws, env={}, platform="darwin")
    assert (
        mac_p.config_dir == Path.home() / "Library" / "Application Support" / "potagent"
    )

    win_p = resolve_paths(
        workspace=ws,
        env={"APPDATA": str(tmp_path / "Roam"), "LOCALAPPDATA": str(tmp_path / "Loc")},
        platform="win32",
    )
    assert win_p.config_dir == tmp_path / "Roam" / "potagent"
    assert win_p.data_dir == tmp_path / "Loc" / "potagent" / "data"

    # Explicit XDG overrides win on macOS/Windows too.
    xdg_mac = resolve_paths(
        workspace=ws,
        env={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        platform="darwin",
    )
    assert xdg_mac.config_dir == tmp_path / "xdg" / "potagent"


def test_detect_git_info_repo_subdir_worktree_detached_and_non_git(
    tmp_path: Path,
) -> None:
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    assert detect_git_info(plain_dir) == GitInfo(
        is_repo=False, branch=None, detached=False
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "-c", "init.defaultBranch=main", "init", str(repo)],
        check=True,
        capture_output=True,
    )
    assert detect_git_info(repo) == GitInfo(is_repo=True, branch="main", detached=False)

    subdir = repo / "src" / "pkg"
    subdir.mkdir(parents=True)
    assert detect_git_info(subdir) == GitInfo(
        is_repo=True, branch="main", detached=False
    )

    subprocess.run(
        ["git", "-C", str(repo), "checkout", "-b", "feat/status-bar"],
        check=True,
        capture_output=True,
    )
    assert detect_git_info(repo) == GitInfo(
        is_repo=True, branch="feat/status-bar", detached=False
    )

    (repo / ".git" / "HEAD").write_text(
        "0123456789abcdef0123456789abcdef01234567\n", encoding="utf-8"
    )
    assert detect_git_info(repo) == GitInfo(
        is_repo=True, branch="0123456", detached=True
    )

    wt_gitdir = tmp_path / "wt_gitdir"
    wt_gitdir.mkdir()
    (wt_gitdir / "HEAD").write_text("ref: refs/heads/wt-branch\n", encoding="utf-8")
    wt_ws = tmp_path / "worktree_ws"
    wt_ws.mkdir()
    (wt_ws / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    assert detect_git_info(wt_ws) == GitInfo(
        is_repo=True, branch="wt-branch", detached=False
    )
