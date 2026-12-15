"""Potagent CLI entry point, argument parsing, and mode dispatch."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from potagent import __version__
from potagent.config import Config, ensure_config_files, load_config
from potagent.images import load_image_file
from potagent.migration import run_migrations
from potagent.paths import AppPaths, resolve_paths
from potagent.providers.llamacpp.client import LlamaClient, fetch_model_props
from potagent.providers.models import format_models_table, select_tui_model
from potagent.providers.types import LlamaConnectionError, LlamaError
from potagent.sessions import (
    LoadedSession,
    list_sessions,
    load_session,
    resolve_session_path,
)

_RESUME_PICKER = object()


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="potagent",
        description="Potagent — Private Open Tiny Agent for llama.cpp",
    )
    parser.add_argument(
        "--version", action="version", version=f"potagent {__version__}"
    )
    parser.add_argument(
        "--url", help="llama-server base URL (default: http://127.0.0.1:9931)"
    )
    parser.add_argument(
        "-m",
        "--model",
        help="Model ID to use (required/selectable in router mode)",
    )
    parser.add_argument(
        "--api-key", help="Bearer API key if llama-server requires --api-key"
    )
    parser.add_argument(
        "-d", "--dir", dest="workspace", type=Path, help="Workspace directory"
    )
    parser.add_argument(
        "--no-reasoning",
        action="store_true",
        help="Hide streamed reasoning_content tokens",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="Disable agent tool calling (plain chat mode)",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Restrict tools to read-only operations (disable file writes and shell)",
    )
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="Disable web_search and web_fetch tools",
    )
    parser.add_argument(
        "--no-auto-compact",
        action="store_true",
        help="Disable automatic context compaction when nearing n_ctx",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="List models reported by llama-server and exit",
    )
    parser.add_argument(
        "-p", "--prompt", help="Run a single prompt non-interactively and exit"
    )
    parser.add_argument(
        "-i",
        "--image",
        dest="images",
        action="append",
        type=Path,
        default=[],
        metavar="PATH",
        help="Attach an image to the -p prompt (repeatable; needs a vision model)",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_session",
        action="store_true",
        help="Resume the most recent session for the current workspace",
    )
    parser.add_argument(
        "-r",
        "--resume",
        nargs="?",
        const=_RESUME_PICKER,
        default=None,
        metavar="ID",
        help="Resume a saved session by ID/path, or open the session picker",
    )
    return parser


def _print_connection_error(url: str, exc: Exception) -> int:
    print(
        f"Cannot reach llama-server at {url}: {exc}\n"
        "Pass --url http://host:port or set POTAGENT_URL.",
        file=sys.stderr,
    )
    return 1


def _load_cli_config(args: argparse.Namespace) -> tuple[AppPaths, Config] | None:
    workspace: Path | None = None
    if args.workspace is not None:
        workspace = args.workspace.expanduser()
        if not workspace.exists():
            print(
                f"Workspace directory not found: {args.workspace}",
                file=sys.stderr,
            )
            return None
        if not workspace.is_dir():
            print(
                f"Workspace path is not a directory: {args.workspace}",
                file=sys.stderr,
            )
            return None

    paths = resolve_paths(workspace=workspace)
    try:
        run_migrations(paths)
    except OSError as exc:
        print(f"Warning: could not run config migrations: {exc}", file=sys.stderr)
    try:
        ensure_config_files(paths)
    except OSError as exc:
        print(f"Warning: could not update config files: {exc}", file=sys.stderr)

    overrides: dict[str, Any] = {
        "server_url": args.url,
        "api_key": args.api_key,
        "model": args.model,
    }
    for flag, key in (
        ("no_reasoning", "show_reasoning"),
        ("no_tools", "enable_tools"),
        ("no_web", "enable_web"),
        ("no_auto_compact", "auto_compact"),
    ):
        if getattr(args, flag):
            overrides[key] = False
    if args.read_only:
        overrides["read_only"] = True

    try:
        cfg = load_config(paths=paths, overrides=overrides)
    except (OSError, ValueError) as exc:
        print(f"Error loading config: {exc}", file=sys.stderr)
        return None
    return paths, cfg


def _run_models_command(cfg: Config) -> int:
    client = LlamaClient(cfg.server_url, api_key=cfg.api_key, timeout=cfg.timeout)
    try:
        server = client.detect_server()
        models = client.list_models()
    except LlamaConnectionError as exc:
        return _print_connection_error(cfg.server_url, exc)
    except LlamaError as exc:
        print(f"Error querying server: {exc}", file=sys.stderr)
        return 1
    print(f"Server: {cfg.server_url} ({server.display_label})")
    print(format_models_table(models))
    return 0


def _resolve_session_resume(
    args: argparse.Namespace, paths: AppPaths
) -> tuple[LoadedSession | None, bool] | None:
    if args.continue_session and args.resume is not None:
        print("Cannot pass both --continue and --resume.", file=sys.stderr)
        return None
    if args.continue_session:
        found = list_sessions(paths.sessions_dir, workspace=paths.workspace)
        if not found:
            print("No saved session found for this workspace.", file=sys.stderr)
            return None
        try:
            return load_session(found[0].path), False
        except (OSError, ValueError) as exc:
            print(f"Error loading session: {exc}", file=sys.stderr)
            return None
    if args.resume is _RESUME_PICKER:
        if args.prompt is not None:
            print(
                "--resume requires a session ID when used with --prompt.",
                file=sys.stderr,
            )
            return None
        return None, True
    if args.resume is not None:
        try:
            sess_path = resolve_session_path(
                paths.sessions_dir, args.resume, workspace=paths.workspace
            )
            return load_session(sess_path), False
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return None
    return None, False


def _run_prompt_command(
    cfg: Config,
    prompt: str,
    loaded_session: LoadedSession | None,
    image_paths: Sequence[Path] = (),
) -> int:
    from potagent.oneshot import connect_and_init, run_turn

    try:
        images = [load_image_file(path) for path in image_paths]
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        state = connect_and_init(cfg, initial_session=loaded_session)
    except LlamaConnectionError as exc:
        return _print_connection_error(cfg.server_url, exc)
    except (LlamaError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if images and state.vision is False:
        model = state.active_model or "The model"
        print(f"Error: {model} has no vision support.", file=sys.stderr)
        return 1

    ok = run_turn(state, prompt, images)
    return 0 if ok else 1


def _run_tui_command(
    cfg: Config,
    paths: AppPaths,
    loaded_session: LoadedSession | None,
    *,
    open_picker: bool,
) -> int:
    client = LlamaClient(cfg.server_url, api_key=cfg.api_key, timeout=cfg.timeout)
    try:
        server = client.detect_server()
        models = client.list_models()
        active_model = select_tui_model(server, models, cfg.model)
    except LlamaConnectionError as exc:
        return _print_connection_error(cfg.server_url, exc)
    except (LlamaError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    props = fetch_model_props(client, server, active_model, models)
    n_ctx = props.n_ctx if props is not None else None
    thinking_caps = props.thinking_caps if props is not None else None
    vision = props.vision if props is not None else None

    from potagent.tui.app import InlineTUI
    from potagent.ui.input import TerminalError

    tui = InlineTUI(
        config=cfg,
        client=client,
        server=server,
        models=models,
        active_model=active_model,
        n_ctx=n_ctx,
        thinking_caps=thinking_caps,
        vision=vision,
        sessions_dir=paths.sessions_dir,
        initial_session=loaded_session,
        open_resume_on_start=open_picker,
    )
    try:
        tui.run()
    except TerminalError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if tui.saved_session_id:
        print(f"\nResume this session with:\npotagent --resume {tui.saved_session_id}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for `potagent` and `pota`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.images and args.prompt is None:
        parser.error("-i/--image requires -p/--prompt")
    loaded = _load_cli_config(args)
    if loaded is None:
        return 1
    paths, cfg = loaded

    if args.models:
        return _run_models_command(cfg)

    resolved = _resolve_session_resume(args, paths)
    if resolved is None:
        return 1
    loaded_session, open_picker = resolved

    if args.prompt is not None:
        return _run_prompt_command(cfg, args.prompt, loaded_session, args.images)

    return _run_tui_command(cfg, paths, loaded_session, open_picker=open_picker)
