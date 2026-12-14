"""Tests for potagent.providers.models sorting, formatting, and selection helpers."""

from __future__ import annotations

import pytest

from potagent.providers.models import (
    format_models_table,
    select_initial_model,
    select_tui_model,
    sort_models,
)
from potagent.providers.types import ModelInfo, ServerInfo


def test_sort_models_orders_by_status_then_id() -> None:
    models = [
        ModelInfo(id="z-unloaded", status="unloaded"),
        ModelInfo(id="b-loaded", status="loaded"),
        ModelInfo(id="m-sleeping", status="sleeping"),
        ModelInfo(id="a-loaded", status="loaded"),
        ModelInfo(id="c-loading", status="loading"),
    ]
    assert [m.id for m in sort_models(models)] == [
        "a-loaded",
        "b-loaded",
        "c-loading",
        "m-sleeping",
        "z-unloaded",
    ]


def test_format_models_table() -> None:
    assert format_models_table([]) == "  (no models reported by server)"
    models = [
        ModelInfo(
            id="vision-m",
            status="loaded",
            n_ctx=32768,
            input_modalities=("text", "image"),
        ),
        ModelInfo(id="text-m", status="unloaded"),
    ]
    table = format_models_table(models, active_model="vision-m")
    lines = table.splitlines()
    assert lines[0] == "  * [1] vision-m [loaded | ctx 32,768 | in:text,image]"
    assert lines[1] == "    [2] text-m [unloaded]"


def test_select_initial_model_single_mode() -> None:
    server = ServerInfo(mode="single", active_model="qwen-local", n_ctx=16384)
    assert server.display_label == "llama-server"
    assert ServerInfo(mode="router").display_label == "llama-server (router)"
    models = [ModelInfo(id="qwen-local", status="loaded")]
    assert select_initial_model(server, models, None) == "qwen-local"


def test_select_initial_model_router_auto_selects_single_loaded() -> None:
    server = ServerInfo(mode="router")
    models = [
        ModelInfo(id="m1", status="unloaded"),
        ModelInfo(id="m2", status="loaded"),
    ]
    assert select_initial_model(server, models, None) == "m2"


def test_select_initial_model_router_requires_explicit_when_none_loaded() -> None:
    server = ServerInfo(mode="router")
    models = [
        ModelInfo(id="m1", status="unloaded"),
        ModelInfo(id="m2", status="unloaded"),
    ]
    with pytest.raises(ValueError, match="Multiple models available"):
        select_initial_model(server, models, None)


def test_select_initial_model_router_rejects_unknown_model() -> None:
    server = ServerInfo(mode="router")
    models = [ModelInfo(id="model-a", status="loaded")]
    with pytest.raises(ValueError, match="not found"):
        select_initial_model(server, models, "missing")


def test_select_tui_model() -> None:
    single = ServerInfo(mode="single", active_model="fallback-model")
    assert select_tui_model(single, [], None) == "fallback-model"
    assert select_tui_model(single, [ModelInfo(id="m1", status="loaded")], None) == "m1"

    router = ServerInfo(mode="router")
    models = [
        ModelInfo(id="m1", status="unloaded"),
        ModelInfo(id="m2", status="loaded"),
    ]
    assert select_tui_model(router, models, "m1") == "m1"
    with pytest.raises(ValueError, match="not found"):
        select_tui_model(router, models, "missing")

    # Single loaded model or sole available model is auto-selected.
    assert select_tui_model(router, models, None) == "m2"
    assert (
        select_tui_model(router, [ModelInfo(id="only", status="unloaded")], None)
        == "only"
    )

    # Ambiguous router models (0 loaded or >=2 loaded) return None for TUI picker.
    two_unloaded = [
        ModelInfo(id="m1", status="unloaded"),
        ModelInfo(id="m2", status="unloaded"),
    ]
    two_loaded = [
        ModelInfo(id="m1", status="loaded"),
        ModelInfo(id="m2", status="loaded"),
    ]
    assert select_tui_model(router, two_unloaded, None) is None
    assert select_tui_model(router, two_loaded, None) is None
