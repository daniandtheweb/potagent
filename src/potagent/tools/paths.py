"""Path helpers for the file tools: resolving paths and explaining missing ones."""

from __future__ import annotations

import difflib
import os
from pathlib import Path, PurePath

# Enough names to find a near miss without slowing down on huge folders.
MAX_SCANNED_NAMES = 5_000
MAX_SUGGESTIONS = 3


def resolve_path(workspace_root: Path, raw_path: str) -> Path:
    """The absolute path a tool argument names.

    Relative paths start at the workspace and "~" is the home folder. Paths
    outside the workspace are allowed.
    """
    return (workspace_root / Path(raw_path).expanduser()).resolve()


def resolve_existing(workspace_root: Path, raw_path: str) -> tuple[Path, str]:
    """The existing path a tool argument names, and how it is shown to the model.

    A missing path raises FileNotFoundError with "Did you mean" suggestions.
    """
    path = resolve_path(workspace_root, raw_path)
    if not path.exists():
        raise FileNotFoundError(missing_path_message(workspace_root, raw_path))
    return path, display_path(workspace_root, path)


def display_path(workspace_root: Path, path: Path) -> str:
    """How a path is shown to the model.

    Relative inside the workspace, absolute outside it.
    """
    try:
        return path.relative_to(workspace_root).as_posix() or "."
    except ValueError:
        return path.as_posix()


def _folder_names(folder: Path) -> list[str]:
    """The entry names of a folder, folders marked with a trailing "/"."""
    names: list[str] = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if len(names) >= MAX_SCANNED_NAMES:
                    break
                is_dir = entry.is_dir()
                names.append(entry.name + "/" if is_dir else entry.name)
    except OSError:
        return []
    return names


def similar_names(names: list[str], wanted: str) -> list[str]:
    """Up to three names that a mistyped name most likely meant.

    The same name in another case comes first, then the same stem with
    another extension, then the closest spellings.
    """
    wanted_lower = wanted.lower()
    wanted_stem = PurePath(wanted_lower).stem
    by_lower = {name.rstrip("/").lower(): name for name in names}

    found: list[str] = []
    if wanted_lower in by_lower:
        found.append(by_lower[wanted_lower])
    for lower, name in by_lower.items():
        if PurePath(lower).stem == wanted_stem and name not in found:
            found.append(name)
    close = difflib.get_close_matches(wanted_lower, list(by_lower), n=MAX_SUGGESTIONS)
    for lower in close:
        if by_lower[lower] not in found:
            found.append(by_lower[lower])
    return [name for name in found if name.rstrip("/") != wanted][:MAX_SUGGESTIONS]


def missing_path_message(workspace_root: Path, raw_path: str) -> str:
    """Why raw_path names nothing, with the names the model probably meant."""
    target = resolve_path(workspace_root, raw_path)
    message = f"File not found: {raw_path}"

    # Walk up to the nearest folder that exists; the first missing part of
    # the path is usually where the mistake is.
    child = target
    folder = target.parent
    while not folder.is_dir() and folder != folder.parent:
        child = folder
        folder = folder.parent

    shown_folder = display_path(workspace_root, folder)
    if child != target:
        shown_child = display_path(workspace_root, child)
        if child.exists():
            message += f"\n{shown_child} is a file, not a folder."
        else:
            message += (
                f"\nThe folder {shown_child} does not exist. "
                f"The nearest folder that does is {shown_folder}."
            )

    suggestions = similar_names(_folder_names(folder), child.name)
    if suggestions:
        # In the file's own folder, suggestions are written like the path the
        # model gave, so they can be passed back as they are.
        base = PurePath(raw_path).parent if child == target else PurePath(shown_folder)
        shown = [
            (base / name.rstrip("/")).as_posix() + ("/" if name.endswith("/") else "")
            for name in suggestions
        ]
        message += "\nDid you mean: " + ", ".join(shown) + "?"
    return message
