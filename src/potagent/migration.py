"""One-shot migrations for config layouts left behind by older Potagent versions."""

from __future__ import annotations

import os

from potagent.paths import AppPaths

# Prompt v2: the built-in prompt replaced the seeded config AGENTS.md as the
# prompt base. An untouched seeded copy is archived as AGENTS.md.bak; a
# customized one is kept and loaded as user instructions.
_MIGRATION_V2_MARKER = ".migrated-prompt-v2"

_LEGACY_DEFAULT_AGENTS_MD = """# Potagent Agent Instructions

You are Potagent, a concise, accurate coding and workspace assistant.

- Use the provided tools when you need to inspect files, modify code, or run \
commands inside the active workspace.
- Keep edits minimal, idiomatic, and verified with tests when applicable.
- For multi-step tasks, use `todo_write` to track a live checklist, marking \
the active step `in_progress` and completed steps `done` as you work.
- Cite only directly observed file paths, symbols, and command outputs.
"""


def run_migrations(paths: AppPaths) -> None:
    """Apply pending one-shot migrations; safe to call on every startup."""
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    marker = paths.config_dir / _MIGRATION_V2_MARKER
    if marker.exists():
        return
    if paths.agents_file.is_file():
        raw = paths.agents_file.read_text(encoding="utf-8", errors="replace").strip()
        if not raw or raw == _LEGACY_DEFAULT_AGENTS_MD.strip():
            os.replace(paths.agents_file, paths.agents_backup_file)
    marker.touch()
