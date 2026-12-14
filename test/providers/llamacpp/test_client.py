"""Tests for potagent.providers.llamacpp.client in single-server and router modes."""

from __future__ import annotations

import json
import threading
import urllib.parse
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from potagent.providers.events import (
    ReasoningDelta,
    StreamDone,
    TextDelta,
    ToolCallDelta,
    UsageProgress,
)
from potagent.providers.llamacpp.client import LlamaClient, fetch_model_props
from potagent.providers.models import model_vision
from potagent.providers.types import (
    LlamaAPIError,
    LlamaError,
    StreamCancel,
    ThinkingCaps,
)


class _MockState:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.requests: list[tuple[str, str, dict[str, list[str]], Any]] = []
        self.loaded_models = {"model-a"}
        self.async_load = False
        self.loading_polls: dict[str, int] = {}
        self.fail_on_load: set[str] = set()
        self.props_500_count = 0
        self.sse_chunks: list[dict[str, Any]] = [
            {"choices": [{"delta": {"reasoning_content": "Let me think."}}]},
            {"choices": [{"delta": {"content": "Hello "}}]},
            {
                "choices": [
                    {
                        "delta": {"content": "world!"},
                        "finish_reason": "stop",
                    }
                ]
            },
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                    "prompt_tokens_details": {"cached_tokens": 12},
                },
                "timings": {
                    "cache_n": 12,
                    "prompt_n": 8,
                    "predicted_n": 10,
                    "prompt_per_second": 120.5,
                    "predicted_per_second": 55.25,
                },
            },
        ]


_PROXY_ERR = "proxy error: Could not establish connection"
_GEMMA_ID = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"


class _MockHandler(BaseHTTPRequestHandler):
    """Fake llama-server; `_mock_server` binds `state` on a per-server subclass."""

    state: _MockState

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, data: Any) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_error(self, code: int, message: str) -> None:
        self._send_json(code, {"error": {"message": message}})

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        self.state.requests.append(("GET", parsed.path, qs, None))
        router = self.state.mode == "router"

        if parsed.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif parsed.path == "/props" and router:
            self._get_router_props(qs)
        elif parsed.path == "/props":
            self._send_json(
                200,
                {
                    "model_alias": "qwen-local",
                    "model_path": "/models/qwen.gguf",
                    "build_info": "b1234",
                    "total_slots": 2,
                    "default_generation_settings": {"n_ctx": 16384},
                },
            )
        elif parsed.path == "/models" and router:
            self._get_router_models()
        elif parsed.path == "/models":
            self._send_error(404, "not found")
        elif parsed.path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": "qwen-local"}]})
        else:
            self._send_error(404, "unknown route")

    def _get_router_props(self, qs: dict[str, list[str]]) -> None:
        state = self.state
        model = qs.get("model", [""])[0]
        if not model:
            self._send_json(
                200,
                {
                    "role": "router",
                    "models_autoload": True,
                    "max_instances": 4,
                    "build_info": "b1234",
                },
            )
            return
        if model in state.loading_polls:
            self._send_error(500, _PROXY_ERR)
            return
        if state.props_500_count > 0:
            state.props_500_count -= 1
            self._send_error(500, _PROXY_ERR)
            return
        autoload_false = qs.get("autoload", ["true"])[0] == "false"
        if model not in state.loaded_models and autoload_false:
            self._send_error(400, "model is not loaded")
            return
        self._send_json(
            200,
            {
                "default_generation_settings": {"n_ctx": 32768},
                "total_slots": 1,
                "model_path": f"/models/{model}.gguf",
                "modalities": {"vision": False},
            },
        )

    def _gemma_status(self) -> dict[str, Any]:
        """Advance the fake async load of the gemma model by one poll."""
        state = self.state
        if _GEMMA_ID not in state.loading_polls:
            loaded = _GEMMA_ID in state.loaded_models
            return {"value": "loaded" if loaded else "unloaded"}
        state.loading_polls[_GEMMA_ID] -= 1
        if state.loading_polls[_GEMMA_ID] > 0:
            return {"value": "loading"}
        state.loading_polls.pop(_GEMMA_ID, None)
        if _GEMMA_ID in state.fail_on_load:
            return {"value": "unloaded", "failed": True}
        state.loaded_models.add(_GEMMA_ID)
        return {"value": "loaded"}

    def _get_router_models(self) -> None:
        self._send_json(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": "model-a",
                        "status": {"value": "loaded"},
                        "memory": {"effective": {"n_ctx": 32768}},
                        "architecture": {
                            "input_modalities": ["text", "image"],
                            "output_modalities": ["text"],
                        },
                    },
                    {
                        "id": _GEMMA_ID,
                        "status": self._gemma_status(),
                        "memory": {"max": {"n_ctx": 131072}},
                    },
                ],
            },
        )

    def do_POST(self) -> None:
        state = self.state
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        state.requests.append(("POST", parsed.path, {}, body))

        if parsed.path == "/models/load":
            target = body["model"]
            if state.async_load:
                state.loading_polls[target] = 3
            else:
                state.loaded_models.add(target)
            self._send_json(200, {"success": True})
        elif parsed.path == "/models/unload":
            state.loaded_models.discard(body["model"])
            self._send_json(200, {"success": True})
        elif parsed.path == "/tokenize":
            self._send_json(200, {"tokens": [1, 2, 3]})
        elif parsed.path == "/v1/chat/completions":
            self._post_chat_completions(body)
        else:
            self._send_error(404, "unknown route")

    def _post_chat_completions(self, body: dict[str, Any]) -> None:
        if body.get("model") == "fail-model":
            self._send_error(400, "bad model")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in self.state.sse_chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@contextmanager
def _mock_server(mode: str) -> Iterator[tuple[str, _MockState]]:
    state = _MockState(mode)
    handler = type("Handler", (_MockHandler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", state
    finally:
        server.shutdown()
        server.server_close()


def test_single_server_detection_and_models() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)

        info = client.detect_server()
        assert info.mode == "single"
        assert info.active_model == "qwen-local"
        assert info.n_ctx == 16384

        models = client.list_models()
        assert len(models) == 1
        assert models[0].id == "qwen-local"
        assert models[0].status == "loaded"

        props = client.get_model_props()
        assert props.n_ctx == 16384


def test_router_mode_detection_props_and_load_unload() -> None:
    with _mock_server("router") as (url, state):
        client = LlamaClient(url, api_key="secret")

        info = client.detect_server()
        assert info.mode == "router"

        models = client.list_models()
        expected_ids = ["model-a", "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"]
        assert [m.id for m in models] == expected_ids
        assert models[0].status == "loaded"
        assert models[0].n_ctx == 32768
        assert models[0].input_modalities == ("text", "image")
        assert models[1].status == "unloaded"
        assert models[1].n_ctx == 131072

        props = client.get_model_props("model-a", router_mode=True, autoload=False)
        assert props.n_ctx == 32768
        assert props.total_slots == 1
        assert props.vision is False
        # /props answers for the loaded model; the model list only fills in.
        assert model_vision(props, models[0]) is False
        assert model_vision(None, models[0]) is True
        assert model_vision(None, models[1]) is None
        fetched = fetch_model_props(client, info, "model-a", models)
        assert fetched is not None and fetched.vision is False

        target_id = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
        with pytest.raises(LlamaAPIError) as exc_info:
            client.get_model_props(target_id, router_mode=True, autoload=False)
        assert exc_info.value.status_code == 400

        assert client.load_model(target_id) == {"success": True}
        loaded_props = client.get_model_props(
            target_id, router_mode=True, autoload=False
        )
        assert loaded_props.model_id == target_id
        assert client.unload_model(target_id) == {"success": True}

        assert any(
            req[0] == "GET" and req[2].get("model") == [target_id]
            for req in state.requests
        )


def test_stream_chat_parses_reasoning_content_tools_and_usage() -> None:
    with _mock_server("router") as (url, state):
        state.sse_chunks[2]["choices"][0]["delta"]["tool_calls"] = [
            {
                "index": 0,
                "id": "call_1",
                "function": {"name": "ping", "arguments": "{}"},
            }
        ]
        client = LlamaClient(url)
        events = list(
            client.stream_chat(
                [{"role": "user", "content": "hi"}],
                model="model-a",
                temperature=0.2,
            )
        )

        assert isinstance(events[0], ReasoningDelta)
        assert events[0].text == "Let me think."
        assert isinstance(events[1], TextDelta)
        assert events[1].text == "Hello "
        assert isinstance(events[2], TextDelta)
        assert events[2].text == "world!"
        assert isinstance(events[3], ToolCallDelta)
        assert events[3].name == "ping"
        assert isinstance(events[4], StreamDone)
        assert events[4].finish_reason == "stop"
        assert events[4].usage is not None
        assert events[4].usage.total_tokens == 30
        assert events[4].usage.cached_tokens == 12
        assert events[4].usage.predicted_per_second == 55.25

        with pytest.raises(LlamaAPIError) as exc_info:
            list(
                client.stream_chat(
                    [{"role": "user", "content": "hi"}], model="fail-model"
                )
            )
        assert exc_info.value.status_code == 400
        assert "bad model" in exc_info.value.message


def test_wait_until_model_loaded_handles_async_loading_and_props_retry() -> None:
    with _mock_server("router") as (url, state):
        state.async_load = True
        state.props_500_count = 2
        client = LlamaClient(url)
        target_id = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
        polls: list[str] = []

        info = client.wait_until_model_loaded(
            target_id,
            poll_interval=0.01,
            on_poll=lambda status, _elapsed: polls.append(status),
        )
        assert info.status == "loaded"
        assert "loading" in polls

        props = client.get_model_props_when_ready(
            target_id, retries=5, retry_delay=0.01
        )
        assert props.n_ctx == 32768


def test_wait_until_model_loaded_reports_failed_load() -> None:
    with _mock_server("router") as (url, state):
        state.async_load = True
        target_id = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
        state.fail_on_load.add(target_id)
        client = LlamaClient(url)

        with pytest.raises(LlamaError, match="failed to load"):
            client.wait_until_model_loaded(target_id, poll_interval=0.01)


def test_list_models_parses_chat_template_kwargs_args() -> None:
    with _mock_server("router") as (url, _state):
        # Verify existing mock handles get_model_props cleanly with ThinkingCaps.
        client = LlamaClient(url)
        props = client.get_model_props("model-a", router_mode=True, autoload=False)
        assert props.thinking_caps == ThinkingCaps()

    # Verify parse_chat_template_kwargs via a tiny custom server response.
    class _ArgsHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            payload = {
                "data": [
                    {
                        "id": "Qwen4-35B-A3B",
                        "status": {
                            "value": "loaded",
                            "args": [
                                "llama-server",
                                "--chat-template-kwargs",
                                json.dumps(
                                    {
                                        "enable_thinking": True,
                                        "reasoning_effort": "high",
                                        "preserve_thinking": True,
                                    }
                                ),
                            ],
                        },
                    }
                ]
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ArgsHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        host, port = srv.server_address
        models = LlamaClient(f"http://{host}:{port}").list_models()
        assert len(models) == 1
        assert models[0].default_chat_template_kwargs == {
            "enable_thinking": True,
            "reasoning_effort": "high",
            "preserve_thinking": True,
        }
    finally:
        srv.shutdown()
        srv.server_close()


def test_base_url_strips_trailing_v1() -> None:
    assert LlamaClient("http://127.0.0.1:8080/v1").base_url == "http://127.0.0.1:8080"
    assert (
        LlamaClient("http://127.0.0.1:8080/api/v1/").base_url
        == "http://127.0.0.1:8080/api"
    )
    with _mock_server("single") as (url, _state):
        client = LlamaClient(f"{url}/v1")
        assert client.detect_server().mode == "single"
        events = list(client.stream_chat([{"role": "user", "content": "hi"}]))
        assert isinstance(events[-1], StreamDone)


def test_stream_chat_reports_live_token_counts() -> None:
    with _mock_server("single") as (url, state):
        state.sse_chunks = [
            # The prompt is still being read: its whole size is known already
            {
                "choices": [{"delta": {}}],
                "prompt_progress": {"total": 40, "cache": 12, "processed": 20},
            },
            {
                "choices": [{"delta": {}}],
                "prompt_progress": {"total": 40, "cache": 12, "processed": 40},
            },
            {
                "choices": [{"delta": {"content": "Hello "}}],
                "timings": {"cache_n": 12, "prompt_n": 28, "predicted_n": 1},
            },
            {
                "choices": [{"delta": {"content": "world!"}, "finish_reason": "stop"}],
                "timings": {"cache_n": 12, "prompt_n": 28, "predicted_n": 2},
            },
            {
                "choices": [],
                "usage": {"prompt_tokens": 40, "completion_tokens": 2},
                "timings": {"cache_n": 12, "prompt_n": 28, "predicted_n": 2},
            },
        ]
        client = LlamaClient(url)
        events = list(client.stream_chat([{"role": "user", "content": "hi"}]))

        assert events[:-1] == [
            UsageProgress(total_tokens=40),
            UsageProgress(total_tokens=41),
            TextDelta(text="Hello "),
            UsageProgress(total_tokens=42),
            TextDelta(text="world!"),
        ]
        assert isinstance(events[-1], StreamDone)
        assert events[-1].usage is not None
        assert events[-1].usage.total_tokens == 42

        payload = next(req[3] for req in state.requests if req[0] == "POST")
        assert payload["return_progress"] is True
        assert payload["timings_per_token"] is True


def test_stream_chat_raises_on_mid_stream_sse_error() -> None:
    with _mock_server("single") as (url, state):
        state.sse_chunks = [
            {"choices": [{"delta": {"content": "partial "}}]},
            {"error": {"code": 500, "message": "slot context overflow"}},
        ]
        client = LlamaClient(url)
        seen: list[Any] = []
        with pytest.raises(LlamaAPIError) as exc_info:
            for ev in client.stream_chat([{"role": "user", "content": "hi"}]):
                seen.append(ev)

        assert seen == [TextDelta(text="partial ")]
        assert exc_info.value.status_code == 500
        assert "slot context overflow" in exc_info.value.message


def test_stream_cancel_detaches_connection_after_stream() -> None:
    with _mock_server("single") as (url, _state):
        client = LlamaClient(url)
        cancel = StreamCancel()
        events = list(
            client.stream_chat(
                [{"role": "user", "content": "hi"}],
                cancel=cancel,
            )
        )
        assert isinstance(events[-1], StreamDone)
        assert cancel._conn is None
