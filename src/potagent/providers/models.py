"""Provider-agnostic model sorting, display formatting, and selection helpers."""

from __future__ import annotations

from potagent.providers.types import ModelInfo, ModelProps, ServerInfo


def sort_models(models: list[ModelInfo]) -> list[ModelInfo]:
    """Sort models with loaded first, then loading/sleeping/unloaded, then ID."""
    priority = {"loaded": 0, "loading": 1, "sleeping": 2, "unloaded": 3}
    return sorted(models, key=lambda m: (priority.get(m.status, 9), m.id))


def format_models_table(
    models: list[ModelInfo], active_model: str | None = None
) -> str:
    """Format available models for terminal display."""
    if not models:
        return "  (no models reported by server)"
    lines: list[str] = []
    for idx, m in enumerate(sort_models(models), start=1):
        marker = "*" if active_model and m.id == active_model else " "
        ctx = f" | ctx {m.n_ctx:,}" if m.n_ctx else ""
        if m.input_modalities != ("text",):
            mods = f" | in:{','.join(m.input_modalities)}"
        else:
            mods = ""
        lines.append(f"  {marker} [{idx}] {m.id} [{m.status}{ctx}{mods}]")
    return "\n".join(lines)


def model_vision(props: ModelProps | None, info: ModelInfo | None) -> bool | None:
    """Whether a model takes images, or None when the server does not say.

    /props answers for a loaded model; the router's model list can only
    confirm vision, since a model it lists without modalities reads as text.
    """
    if props is not None and props.vision is not None:
        return props.vision
    if info is not None and "image" in info.input_modalities:
        return True
    return None


def select_initial_model(
    server: ServerInfo,
    models: list[ModelInfo],
    requested: str | None,
) -> str | None:
    """Resolve which model ID to target based on server mode and model list."""
    if requested:
        if server.mode == "router" and models:
            known = {m.id for m in models}
            if requested not in known:
                available = "\n".join(
                    f"  - {m.id} [{m.status}]" for m in sort_models(models)
                )
                raise ValueError(
                    f"Model {requested!r} not found on router server.\n"
                    f"Available models:\n{available}"
                )
        return requested

    if server.mode == "single":
        return models[0].id if models else server.active_model

    ordered = sort_models(models)
    if not ordered:
        raise ValueError("Router server reported no models.")

    loaded = [m for m in ordered if m.status == "loaded"]
    if len(loaded) == 1:
        return loaded[0].id
    if len(ordered) == 1:
        return ordered[0].id
    if loaded:
        return loaded[0].id
    raise ValueError(
        "Multiple models available in router mode and none are loaded. "
        "Pass --model <id> or run `pota --models`."
    )


def select_tui_model(
    server: ServerInfo,
    models: list[ModelInfo],
    requested: str | None,
) -> str | None:
    """Resolve initial model for the interactive TUI, allowing picker fallback."""
    if requested:
        return select_initial_model(server, models, requested)
    if server.mode == "single":
        return models[0].id if models else server.active_model
    loaded = [m for m in models if m.status == "loaded"]
    if len(loaded) == 1:
        return loaded[0].id
    if len(models) == 1:
        return models[0].id
    return None
