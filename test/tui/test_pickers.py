"""Tests for interactive TUI pickers and non-blocking model loading."""

from __future__ import annotations

import io
import threading
from pathlib import Path

from potagent.config import Config
from potagent.providers.llamacpp.client import LlamaClient
from potagent.providers.types import ModelInfo
from potagent.sessions import SessionSummary
from potagent.tui.app import InlineTUI
from potagent.tui.overlays.base import PickerOverlay, run_overlay
from potagent.ui.ansi import strip_ansi
from potagent.ui.pickers import SessionPickerState, render_session_picker
from test.providers.llamacpp.test_client import _mock_server
from test.tui.helpers import keys_from_text


def test_inline_tui_async_model_load_and_markdown_rendering() -> None:
    with _mock_server("router") as (url, state):
        state.async_load = True
        state.props_500_count = 1
        state.sse_chunks = [
            {"choices": [{"delta": {"content": "* **Bold** item"}}]},
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 4,
                    "total_tokens": 9,
                },
            },
        ]
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        scripted: list[tuple[str, str]] = [
            *keys_from_text("gemma"),
            ("enter", ""),
            *keys_from_text("hi"),
            ("enter", ""),
        ]
        done_waiting = False

        def next_key() -> tuple[str, str]:
            nonlocal done_waiting
            if scripted:
                return scripted.pop(0)
            if not done_waiting:
                done_waiting = True
                assert tui._loading_done.wait(timeout=5.0)
                return ("tick", "")
            return ("ctrl+d", "")

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model=None,
            n_ctx=None,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (100, 24),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        output = out.getvalue()
        target = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
        assert "proxy error" not in output
        assert f"Ready: {target}" in output
        assert tui.active_model == target
        assert "• Bold item" in strip_ansi(output)
        assert "**Bold**" not in strip_ansi(output)


def test_non_blocking_load_queues_prompt_until_ready() -> None:
    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        server = client.detect_server()
        models = client.list_models()
        out = io.StringIO()

        load_started = threading.Event()
        allow_finish = threading.Event()
        orig_wait = client.wait_until_model_loaded

        def gated_wait(model: str, **kwargs: object) -> ModelInfo:
            load_started.set()
            assert allow_finish.wait(timeout=5.0)
            return orig_wait(model, **kwargs)  # type: ignore[arg-type]

        client.wait_until_model_loaded = gated_wait  # type: ignore[method-assign]

        queue: list[tuple[str, str]] = [
            *keys_from_text("/model gem"),
            ("tab", ""),
            ("enter", ""),
        ]
        phase = 0

        def next_key() -> tuple[str, str]:
            nonlocal phase
            if queue:
                return queue.pop(0)
            if phase == 0:
                phase = 1
                assert load_started.wait(timeout=5.0)
                assert tui._loading_model == "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
                # User types and sends a prompt while model is still loading.
                queue.extend([*keys_from_text("hello"), ("enter", "")])
                return queue.pop(0)
            if phase == 1:
                phase = 2
                assert tui._pending_prompts == ["hello"]
                allow_finish.set()
                assert tui._loading_done.wait(timeout=5.0)
                return ("tick", "")
            if phase == 2:
                phase = 3
                return ("ctrl+d", "")
            return ("eof", "")

        tui = InlineTUI(
            config=Config(server_url=url),
            client=client,
            server=server,
            models=models,
            active_model="model-a",
            n_ctx=32768,
            out=out,
            key_reader=next_key,
            size_fn=lambda: (100, 24),
            clipboard_fn=lambda _t: None,
        )
        tui.run()

        output = out.getvalue()
        assert "Queued while ggml-org/gemma-3-4b-it-GGUF:Q4_K_M loads" in output
        assert "Hello world!" in output
        assert tui.messages == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "Hello world!"},
        ]
        assert tui._pending_prompts == []


def _sessions(count: int) -> list[SessionSummary]:
    return [
        SessionSummary(
            id=f"session-{i:02d}",
            path=Path(f"/tmp/session-{i:02d}.jsonl"),
            workspace="/tmp/repo",
            created_at=0.0,
            updated_at=0.0,
            turn_count=1,
            branch_count=1,
        )
        for i in range(count)
    ]


def _picked_id(picker: SessionPickerState) -> str | None:
    session = picker.selected_session()
    return session.id if session is not None else None


def _router_tui(url: str, client: LlamaClient) -> InlineTUI:
    return InlineTUI(
        config=Config(server_url=url),
        client=client,
        server=client.detect_server(),
        models=client.list_models(),
        active_model="model-a",
        n_ctx=32768,
        out=io.StringIO(),
        size_fn=lambda: (100, 24),
        clipboard_fn=lambda _t: None,
    )


def test_background_redraw_draws_the_picker_over_the_chat_and_footer() -> None:
    with _mock_server("router") as (url, _state):
        tui = _router_tui(url, LlamaClient(url))
        picker = SessionPickerState(_sessions(3))
        renders = [0]

        def render_fn(
            state: SessionPickerState, **kw: object
        ) -> tuple[list[str], int, int]:
            renders[0] += 1
            return render_session_picker(state, **kw)  # type: ignore[arg-type]

        calls = [0]

        def next_key() -> tuple[str, str]:
            calls[0] += 1
            if calls[0] > 1:
                return ("esc", "")
            # A model-loader thread asks for a redraw while the picker is open.
            before = renders[0]
            worker = threading.Thread(target=tui._draw_footer)
            worker.start()
            worker.join(timeout=5.0)
            assert renders[0] == before + 1
            frame = tui._last_frame_plain
            picker_row = next(
                i for i, row in enumerate(frame) if "Resume Session" in row
            )
            assert picker_row < tui._chat_height
            # The footer is still drawn under the picker.
            assert any("model-a" in row for row in frame[tui._chat_height :])
            return ("tick", "")

        box = PickerOverlay(picker, render_fn)
        assert run_overlay(tui, box, next_key) is False
        assert tui._overlay is None
        assert renders[0] == 3


def test_picker_overlay_keys_filter_page_and_pick() -> None:
    picker = SessionPickerState(_sessions(30))
    tabs: list[str] = []
    box = PickerOverlay(
        picker, render_session_picker, max_visible=10, on_tab=lambda: tabs.append("tab")
    )
    lines, metas, cursor = box.render(80, 20, False)
    assert len(lines) == len(metas) == 14
    assert cursor == (1, 11)
    assert "Enter resume" in lines[-1]
    assert metas[0].max_col == 0 and metas[3].max_col == 77

    assert box.handle_key("page_down", "") is None
    assert _picked_id(picker) == "session-10"
    for _ in range(5):
        box.handle_key("page_down", "")
    assert _picked_id(picker) == "session-29"
    box.scroll(-3)
    assert _picked_id(picker) == "session-26"
    box.handle_key("tab", "")
    assert tabs == ["tab"]
    for ch in "session-07":
        box.handle_key("char", ch)
    assert _picked_id(picker) == "session-07"
    assert box.handle_key("enter", "") is True
    assert box.handle_key("esc", "") is False


def test_failed_model_load_restores_previous_model() -> None:
    from potagent.providers.types import LlamaError

    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        tui = _router_tui(url, client)

        def failing_wait(model: str, **_kwargs: object) -> ModelInfo:
            raise LlamaError(f"Model {model!r} failed to load on llama-server")

        client.wait_until_model_loaded = failing_wait  # type: ignore[method-assign]
        tui._switch_and_load_model("broken-model")
        assert tui._loading_done.wait(timeout=5.0)

        assert tui.active_model == "model-a"
        assert tui._loading_model is None
        assert tui.n_ctx == 32768


def test_esc_cancels_in_flight_model_load() -> None:
    with _mock_server("router") as (url, _state):
        client = LlamaClient(url)
        tui = _router_tui(url, client)
        load_started = threading.Event()
        allow_finish = threading.Event()
        orig_wait = client.wait_until_model_loaded

        def gated_wait(model: str, **kwargs: object) -> ModelInfo:
            load_started.set()
            assert allow_finish.wait(timeout=5.0)
            return orig_wait(model, **kwargs)  # type: ignore[arg-type]

        client.wait_until_model_loaded = gated_wait  # type: ignore[method-assign]
        target = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
        tui._switch_and_load_model(target)
        assert load_started.wait(timeout=5.0)
        tui._pending_prompts.append("queued")
        assert tui.active_model == target

        assert tui._process_key("esc", "", lambda: ("eof", ""), poll_stdin=False)
        assert tui._loading_model is None
        assert tui.active_model == "model-a"
        assert tui._pending_prompts == []
        assert tui._loading_done.is_set()

        # The loader finishing later must not switch the model after all.
        allow_finish.set()
        for thread in threading.enumerate():
            if thread is not threading.current_thread() and thread.daemon:
                thread.join(timeout=2.0)
        assert tui.active_model == "model-a"
        assert tui.n_ctx == 32768
