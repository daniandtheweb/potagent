"""Path resolution for Potagent configuration, data, cache, and workspace."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class GitInfo:
    """Git repository and active branch state for a workspace directory."""

    is_repo: bool = False
    branch: str | None = None
    detached: bool = False


def find_git_root(start: Path) -> Path | None:
    """The nearest folder from start upwards that holds a .git entry."""
    for folder in (start, *start.parents):
        if (folder / ".git").exists():
            return folder
    return None


def _find_git_dir(start: Path) -> Path | None:
    try:
        for candidate in (start, *start.parents):
            dot_git = candidate / ".git"
            if dot_git.is_dir():
                return dot_git
            if dot_git.is_file():
                first = (
                    dot_git.read_text(encoding="utf-8", errors="replace")
                    .splitlines()[0]
                    .strip()
                )
                if first.startswith("gitdir:"):
                    raw = first[len("gitdir:") :].strip()
                    git_path = Path(raw)
                    if not git_path.is_absolute():
                        git_path = (candidate / git_path).resolve()
                    if git_path.is_dir():
                        return git_path
    except (OSError, IndexError):
        return None
    return None


def _detect_git_via_cli(workspace: Path) -> GitInfo:
    try:
        sym = subprocess.run(
            ["git", "-C", str(workspace), "symbolic-ref", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=0.5,
        )
        if sym.returncode == 0 and sym.stdout.strip():
            return GitInfo(is_repo=True, branch=sym.stdout.strip(), detached=False)
        rev = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=0.5,
        )
        if rev.returncode == 0 and rev.stdout.strip():
            return GitInfo(is_repo=True, branch=rev.stdout.strip(), detached=True)
    except (OSError, subprocess.SubprocessError):
        return GitInfo(is_repo=True)
    return GitInfo(is_repo=True)


def detect_git_info(workspace: Path) -> GitInfo:
    """Detect whether workspace is inside a git repo and its active branch."""
    try:
        start = workspace.resolve()
    except OSError:
        start = workspace
    if start.is_file():
        start = start.parent

    git_dir = _find_git_dir(start)
    if git_dir is None:
        return GitInfo(is_repo=False)

    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return GitInfo(is_repo=False)

    try:
        head = head_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return GitInfo(is_repo=True)

    if head.startswith("ref:"):
        ref = head[4:].strip()
        if ref == "refs/heads/.invalid":
            return _detect_git_via_cli(start)
        if ref.startswith("refs/heads/"):
            return GitInfo(
                is_repo=True,
                branch=ref[len("refs/heads/") :],
                detached=False,
            )
        if ref.startswith("refs/"):
            ref = ref[len("refs/") :]
        return GitInfo(is_repo=True, branch=ref or None, detached=False)

    if len(head) >= 7 and all(ch in "0123456789abcdefABCDEF" for ch in head):
        return GitInfo(is_repo=True, branch=head[:7], detached=True)

    return GitInfo(is_repo=True, branch=None, detached=False)


@dataclass(frozen=True, slots=True)
class AppPaths:
    """Resolved directories and config file locations for a Potagent invocation."""

    workspace: Path
    config_dir: Path
    data_dir: Path
    sessions_dir: Path
    config_file: Path
    config_backup_file: Path
    agents_file: Path
    agents_backup_file: Path
    project_config_file: Path
    project_agents_file: Path
    project_claude_file: Path
    # The Agent Skills standard location, shared with other harnesses
    user_skills_dir: Path


def resolve_paths(
    workspace: Path | None = None,
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
) -> AppPaths:
    """Resolve workspace and OS-native/XDG/POTAGENT_HOME paths without writing."""
    environ = os.environ if env is None else env
    ws = (workspace or Path.cwd()).resolve()
    plat = sys.platform if platform is None else platform

    potagent_home = environ.get("POTAGENT_HOME")
    if potagent_home:
        home = Path(potagent_home).expanduser()
        config_dir = home / "config"
        data_dir = home / "data"
    else:
        cfg_env = environ.get("XDG_CONFIG_HOME")
        dat_env = environ.get("XDG_DATA_HOME")

        if plat == "darwin":
            app_support = Path.home() / "Library" / "Application Support" / "potagent"
            config_dir = (
                Path(cfg_env).expanduser() / "potagent" if cfg_env else app_support
            )
            data_dir = (
                Path(dat_env).expanduser() / "potagent"
                if dat_env
                else app_support / "data"
            )
        elif plat == "win32":
            roaming = Path(
                environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming")
            ).expanduser()
            local = Path(
                environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
            ).expanduser()
            config_dir = (
                Path(cfg_env).expanduser() if cfg_env else roaming
            ) / "potagent"
            data_dir = (
                Path(dat_env).expanduser() / "potagent"
                if dat_env
                else local / "potagent" / "data"
            )
        else:
            config_base = Path(cfg_env or (Path.home() / ".config")).expanduser()
            data_base = Path(dat_env or (Path.home() / ".local" / "share")).expanduser()
            config_dir = config_base / "potagent"
            data_dir = data_base / "potagent"

    return AppPaths(
        workspace=ws,
        config_dir=config_dir,
        data_dir=data_dir,
        sessions_dir=data_dir / "sessions",
        config_file=config_dir / "config.toml",
        config_backup_file=config_dir / "config.toml.bak",
        agents_file=config_dir / "AGENTS.md",
        agents_backup_file=config_dir / "AGENTS.md.bak",
        project_config_file=ws / ".potagent.toml",
        project_agents_file=ws / "AGENTS.md",
        project_claude_file=ws / "CLAUDE.md",
        user_skills_dir=Path.home() / ".agents" / "skills",
    )
