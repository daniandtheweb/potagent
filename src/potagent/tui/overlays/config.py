"""The /config panel: where the settings come from and what they are."""

from __future__ import annotations

from typing import TYPE_CHECKING

from potagent.agent import read_instructions_file, resolve_project_instructions
from potagent.paths import resolve_paths
from potagent.tui.overlays import base
from potagent.tui.overlays.base import KeyReader
from potagent.tui.overlays.thinking import format_bool_opt

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def show_config(tui: InlineTUI, next_key: KeyReader) -> None:
    """Show the config files in use and the current settings."""
    paths = resolve_paths(workspace=tui.config.workspace)
    t_state = format_bool_opt(tui.config.thinking_enabled)
    user_agents = tui.config.agents_file or paths.agents_file
    active_proj = resolve_project_instructions(
        tui.config.project_agents_file or paths.project_agents_file,
        tui.config.project_claude_file or paths.project_claude_file,
        agents_file=user_agents,
    )
    user_txt = read_instructions_file(user_agents)
    user_display = str(user_agents) if user_txt is not None else "(none)"
    proj_display = str(active_proj[0]) if active_proj is not None else "(none)"
    proj_toml = (
        str(paths.project_config_file)
        if paths.project_config_file.is_file()
        else "(none)"
    )
    eff_str = tui.config.thinking_effort or "default"
    pres_str = format_bool_opt(tui.config.preserve_thinking)
    cfg_lines = [
        f"Config directory: {tui.config.config_dir or paths.config_dir}",
        f"  config.toml:   {paths.config_file}",
        f"  user instr:    {user_display}",
        f"  project .toml: {proj_toml}",
        f"  project instr: {proj_display}",
        f"Settings: tools={'on' if tui._tools_enabled else 'off'} • "
        f"read_only={'on' if tui._read_only else 'off'} • "
        f"thinking={t_state} • effort={eff_str} • preserve={pres_str}",
        f"UI defaults: collapse_thinking={tui.config.collapse_thinking} • "
        f"collapse_tools={tui.config.collapse_tools} • "
        f"show_turn_stats={tui.config.show_turn_stats}",
    ]
    base.show_panel(tui, "Config", "\n".join(cfg_lines), next_key)
