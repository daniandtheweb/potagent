"""Zero-dependency HTTP/SSE client for llama.cpp (single and router modes)."""

from __future__ import annotations

import contextlib
import http.client
import json
import ssl
import time
import urllib.parse
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any

from potagent.providers.events import (
    ReasoningDelta,
    StreamDone,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
    UsageProgress,
    UsageStats,
)
from potagent.providers.llamacpp.thinking import (
    merge_thinking_defaults,
    parse_chat_template_kwargs,
    parse_thinking_caps,
)
from potagent.providers.models import model_vision
from potagent.providers.types import (
    LlamaAPIError,
    LlamaConnectionError,
    LlamaError,
    ModelInfo,
    ModelProps,
    ServerInfo,
    StreamCancel,
    ThinkingCaps,
)


def _extract_error_message(body: str, reason: str) -> str:
    if not body:
        return reason or "Request failed"
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return body.strip() or reason or "Request failed"

    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
        if parsed.get("message"):
            return str(parsed["message"])
    return body.strip() or reason or "Request failed"


def _parse_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _parse_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _build_usage_stats(
    usage_raw: Mapping[str, Any] | None,
    timings_raw: Mapping[str, Any] | None,
) -> UsageStats | None:
    if not usage_raw and not timings_raw:
        return None

    usage = usage_raw or {}
    timings = timings_raw or {}

    cache_n = _parse_int(timings.get("cache_n"))
    prompt_n = _parse_int(timings.get("prompt_n"))
    predicted_n = _parse_int(timings.get("predicted_n"))

    prompt_details = usage.get("prompt_tokens_details")
    cached_from_usage = (
        _parse_int(prompt_details.get("cached_tokens"))
        if isinstance(prompt_details, Mapping)
        else None
    )

    prompt_tokens = _parse_int(usage.get("prompt_tokens"))
    if prompt_tokens is None and (cache_n is not None or prompt_n is not None):
        prompt_tokens = (cache_n or 0) + (prompt_n or 0)

    completion_tokens = _parse_int(usage.get("completion_tokens"))
    if completion_tokens is None and predicted_n is not None:
        completion_tokens = predicted_n

    total_tokens = _parse_int(usage.get("total_tokens"))
    if total_tokens is None and (
        prompt_tokens is not None or completion_tokens is not None
    ):
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

    cached_tokens = cache_n if cache_n is not None else (cached_from_usage or 0)

    return UsageStats(
        prompt_tokens=prompt_tokens or 0,
        completion_tokens=completion_tokens or 0,
        total_tokens=total_tokens or 0,
        cached_tokens=cached_tokens,
        prompt_per_second=_parse_float(timings.get("prompt_per_second")),
        predicted_per_second=_parse_float(timings.get("predicted_per_second")),
    )


def _extract_model_n_ctx(item: Mapping[str, Any]) -> int | None:
    memory = item.get("memory")
    if not isinstance(memory, Mapping):
        return None
    for key in ("effective", "max"):
        bucket = memory.get(key)
        if isinstance(bucket, Mapping):
            parsed_ctx = _parse_int(bucket.get("n_ctx"))
            if parsed_ctx:
                return parsed_ctx
    return None


def _parse_model_info(item: Mapping[str, Any]) -> ModelInfo | None:
    model_id = item.get("id")
    if not model_id:
        return None

    status_raw = item.get("status")
    if isinstance(status_raw, Mapping) and status_raw.get("value"):
        status = str(status_raw["value"])
        failed = bool(status_raw.get("failed", False))
        default_ctk = parse_chat_template_kwargs(status_raw.get("args"))
    else:
        status = "loaded"
        failed = False
        default_ctk = {}

    arch = item.get("architecture")
    input_mods: tuple[str, ...] = ("text",)
    if isinstance(arch, Mapping):
        in_raw = arch.get("input_modalities")
        if isinstance(in_raw, list) and in_raw:
            input_mods = tuple(str(x) for x in in_raw)

    return ModelInfo(
        id=str(model_id),
        status=status,
        n_ctx=_extract_model_n_ctx(item),
        input_modalities=input_mods,
        failed=failed,
        default_chat_template_kwargs=default_ctk,
    )


def _build_chat_payload(
    messages: list[dict[str, Any]],
    *,
    model: str | None,
    tools: list[dict[str, Any]] | None,
    temperature: float | None,
    max_tokens: int | None,
    cache_prompt: bool,
    extra_body: dict[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        # Token counts while the prompt is read and with every chunk, for
        # the live context meter (see _live_total_tokens)
        "return_progress": True,
        "timings_per_token": True,
        "cache_prompt": cache_prompt,
    }
    if model:
        payload["model"] = model
    if tools:
        payload["tools"] = tools
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if extra_body:
        payload.update(extra_body)
    return payload


def _live_total_tokens(chunk: Mapping[str, Any]) -> int | None:
    """
    The tokens in the context so far, if the chunk tells: the size of the
    prompt while llama-server still reads it, then the prompt plus what was
    generated. The last chunk is left to the usage it carries.
    """
    if "usage" in chunk:
        return None
    progress = chunk.get("prompt_progress")
    if isinstance(progress, Mapping):
        return _parse_int(progress.get("total"))
    timings = chunk.get("timings")
    if not isinstance(timings, Mapping):
        return None
    counts = [
        _parse_int(timings.get(key)) for key in ("cache_n", "prompt_n", "predicted_n")
    ]
    if all(count is None for count in counts):
        return None
    return sum(count or 0 for count in counts)


def _raise_if_stream_error(chunk: Mapping[str, Any], raw_data: str) -> None:
    err = chunk.get("error")
    if not err:
        return
    raw_code = _parse_int(err.get("code")) if isinstance(err, Mapping) else None
    code = raw_code if raw_code is not None and raw_code >= 400 else 500
    msg = _extract_error_message(raw_data, "Stream error")
    raise LlamaAPIError(code, msg, raw_data)


def _parse_sse_data_line(
    raw_line: bytes,
) -> tuple[str, Mapping[str, Any] | None]:
    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
    if not line or line.startswith(":") or not line.startswith("data:"):
        return ("skip", None)
    data_str = line[5:].lstrip()
    if data_str == "[DONE]":
        return ("done", None)
    try:
        chunk = json.loads(data_str)
    except json.JSONDecodeError:
        return ("skip", None)
    if not isinstance(chunk, Mapping):
        return ("skip", None)
    _raise_if_stream_error(chunk, data_str)
    return ("chunk", chunk)


def _extract_first_choice(chunk: Mapping[str, Any]) -> Mapping[str, Any] | None:
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    return choice if isinstance(choice, Mapping) else None


def _iter_choice_deltas(choice: Mapping[str, Any]) -> Iterator[StreamEvent]:
    delta = choice.get("delta")
    if not isinstance(delta, Mapping):
        return
    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        yield ReasoningDelta(text=reasoning)
    content = delta.get("content")
    if isinstance(content, str) and content:
        yield TextDelta(text=content)
    tool_calls = delta.get("tool_calls")
    if not isinstance(tool_calls, list):
        return
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        func = tc.get("function")
        func_map = func if isinstance(func, Mapping) else {}
        func_name = func_map.get("name")
        yield ToolCallDelta(
            index=int(tc.get("index") or 0),
            id=str(tc["id"]) if tc.get("id") else None,
            name=str(func_name) if func_name else None,
            arguments_delta=str(func_map.get("arguments") or ""),
        )


class LlamaClient:
    """Minimal HTTP/SSE client supporting llama-server single and router modes."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid llama-server URL: {base_url!r}")
        self._scheme = parsed.scheme
        self._netloc = parsed.netloc
        base_path = parsed.path.rstrip("/")
        if base_path == "/v1" or base_path.endswith("/v1"):
            base_path = base_path[:-3].rstrip("/")
        self._base_path = base_path
        self.base_url = f"{self._scheme}://{self._netloc}{self._base_path}"
        self.api_key = api_key
        self.timeout = timeout

    def _open_connection(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._netloc,
                timeout=self.timeout,
                context=ssl.create_default_context(),
            )
        return http.client.HTTPConnection(self._netloc, timeout=self.timeout)

    def _build_path(self, path: str, params: Mapping[str, str] | None = None) -> str:
        clean_path = "/" + path.lstrip("/")
        full_path = f"{self._base_path}{clean_path}" if self._base_path else clean_path
        if params:
            return f"{full_path}?{urllib.parse.urlencode(params)}"
        return full_path

    def _headers(
        self,
        *,
        has_body: bool = False,
        accept: str = "application/json",
    ) -> dict[str, str]:
        headers = {"Accept": accept}
        if has_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> Any:
        target = self._build_path(path, params)
        body_bytes = json.dumps(payload).encode() if payload is not None else None
        conn = self._open_connection()
        try:
            conn.request(
                method,
                target,
                body=body_bytes,
                headers=self._headers(has_body=payload is not None),
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
        except (OSError, http.client.HTTPException) as exc:
            raise LlamaConnectionError(
                f"Failed to reach {self.base_url}{target}: {exc}"
            ) from exc
        finally:
            conn.close()

        if resp.status >= 400:
            msg = _extract_error_message(raw, resp.reason)
            raise LlamaAPIError(resp.status, msg, raw)

        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LlamaError(f"Invalid JSON from {target}: {exc}") from exc

    def detect_server(self) -> ServerInfo:
        """Detect whether llama-server is running in single-model or router mode."""
        data = self._request_json("GET", "/props")
        if not isinstance(data, dict):
            raise LlamaError("Unexpected response from GET /props")

        if data.get("role") == "router":
            return ServerInfo(
                mode="router",
                active_model=None,
                n_ctx=None,
            )

        gen_settings = data.get("default_generation_settings")
        n_ctx = (
            _parse_int(gen_settings.get("n_ctx"))
            if isinstance(gen_settings, Mapping)
            else None
        )
        active_model = data.get("model_alias") or data.get("model_path")
        return ServerInfo(
            mode="single",
            active_model=str(active_model) if active_model else None,
            n_ctx=n_ctx,
            thinking_caps=parse_thinking_caps(data),
        )

    def list_models(self) -> list[ModelInfo]:
        """List available models from GET /models (with fallback to GET /v1/models)."""
        try:
            data = self._request_json("GET", "/models")
        except LlamaAPIError as exc:
            if exc.status_code != 404:
                raise
            data = self._request_json("GET", "/v1/models")

        if not isinstance(data, Mapping):
            return []

        items = data.get("data")
        if not isinstance(items, list):
            return []

        result: list[ModelInfo] = []
        for item in items:
            if isinstance(item, Mapping):
                parsed_model = _parse_model_info(item)
                if parsed_model is not None:
                    result.append(parsed_model)
        return result

    def get_model_props(
        self,
        model: str | None = None,
        *,
        router_mode: bool = False,
        autoload: bool = False,
    ) -> ModelProps:
        """Fetch /props for the active model (single) or a given model (router)."""
        params: dict[str, str] | None = None
        if router_mode:
            if not model:
                raise ValueError("model is required for /props in router mode")
            params = {
                "model": model,
                "autoload": "true" if autoload else "false",
            }

        data = self._request_json("GET", "/props", params=params)
        if not isinstance(data, Mapping):
            raise LlamaError("Unexpected response from GET /props")

        gen_settings = data.get("default_generation_settings")
        n_ctx = (
            _parse_int(gen_settings.get("n_ctx"))
            if isinstance(gen_settings, Mapping)
            else None
        )
        modalities = data.get("modalities")
        vision = (
            bool(modalities["vision"])
            if isinstance(modalities, Mapping) and "vision" in modalities
            else None
        )
        fallback_id = data.get("model_alias") or data.get("model_path") or ""
        resolved_id = model or str(fallback_id)
        return ModelProps(
            model_id=resolved_id,
            n_ctx=n_ctx,
            total_slots=_parse_int(data.get("total_slots")),
            model_path=str(data.get("model_path") or ""),
            thinking_caps=parse_thinking_caps(data),
            vision=vision,
        )

    def load_model(self, model: str) -> dict[str, Any]:
        """Load a model in router mode via POST /models/load."""
        data = self._request_json("POST", "/models/load", payload={"model": model})
        return data if isinstance(data, dict) else {"success": True}

    def _trigger_model_load(self, model: str, current: ModelInfo | None) -> None:
        if current is not None and current.status == "sleeping":
            with contextlib.suppress(LlamaError):
                self.get_model_props(model, router_mode=True, autoload=True)
            return
        if current is None or current.status == "unloaded":
            try:
                self.load_model(model)
            except LlamaAPIError as exc:
                if not (
                    exc.status_code == 400 and "already running" in exc.message.lower()
                ):
                    raise

    def wait_until_model_loaded(
        self,
        model: str,
        *,
        poll_interval: float = 0.25,
        timeout: float | None = None,
        on_poll: Callable[[str, float], None] | None = None,
    ) -> ModelInfo:
        """Trigger model load/wake in router mode and wait until status == 'loaded'."""
        start = time.monotonic()
        wait_timeout = self.timeout if timeout is None else timeout
        deadline = start + wait_timeout

        models = self.list_models()
        current = next((m for m in models if m.id == model), None)
        if current is not None and current.status == "loaded":
            return current

        self._trigger_model_load(model, current)

        while True:
            models = self.list_models()
            match = next((m for m in models if m.id == model), None)
            elapsed = time.monotonic() - start
            status = match.status if match is not None else "unknown"
            if on_poll is not None:
                on_poll(status, elapsed)

            if match is not None:
                if match.status == "loaded":
                    return match
                if match.status == "unloaded" and match.failed:
                    raise LlamaError(f"Model {model!r} failed to load on llama-server")
                if match.status == "unloaded" and elapsed > 2.0:
                    raise LlamaError(f"Model {model!r} returned to unloaded state")

            if time.monotonic() >= deadline:
                raise LlamaError(f"Timed out waiting for model {model!r} to load")
            time.sleep(poll_interval)

    def get_model_props_when_ready(
        self,
        model: str,
        *,
        retries: int = 8,
        retry_delay: float = 0.25,
    ) -> ModelProps:
        """Query router /props, retrying transient 5xx proxy errors after model load."""
        for attempt in range(retries):
            try:
                return self.get_model_props(model, router_mode=True, autoload=False)
            except LlamaAPIError as exc:
                if exc.status_code in (500, 502, 503) and attempt + 1 < retries:
                    time.sleep(retry_delay)
                    continue
                raise
            except LlamaConnectionError:
                if attempt + 1 < retries:
                    time.sleep(retry_delay)
                    continue
                raise
        raise LlamaError(f"Could not fetch props for {model!r}")

    def unload_model(self, model: str) -> dict[str, Any]:
        """Unload a model in router mode via POST /models/unload."""
        data = self._request_json("POST", "/models/unload", payload={"model": model})
        return data if isinstance(data, dict) else {"success": True}

    def _open_sse_response(
        self,
        conn: http.client.HTTPConnection,
        target: str,
        body_bytes: bytes,
    ) -> http.client.HTTPResponse:
        conn.request(
            "POST",
            target,
            body=body_bytes,
            headers=self._headers(has_body=True, accept="text/event-stream"),
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err_raw = resp.read().decode("utf-8", errors="replace")
            raise LlamaAPIError(
                resp.status,
                _extract_error_message(err_raw, resp.reason),
                err_raw,
            )
        return resp

    def _iter_sse_events(
        self,
        resp: http.client.HTTPResponse,
        *,
        cancel: StreamCancel | None,
    ) -> Iterator[StreamEvent]:
        finish_reason: str | None = None
        last_usage_raw: Mapping[str, Any] | None = None
        last_timings_raw: Mapping[str, Any] | None = None
        live_tokens: int | None = None

        while True:
            if cancel is not None and cancel.is_cancelled:
                yield StreamDone(
                    finish_reason="cancelled",
                    usage=_build_usage_stats(last_usage_raw, last_timings_raw),
                )
                return

            raw_line = resp.readline()
            if not raw_line:
                break
            kind, chunk = _parse_sse_data_line(raw_line)
            if kind == "done":
                break
            if kind != "chunk" or chunk is None:
                continue

            if isinstance(chunk.get("usage"), Mapping):
                last_usage_raw = chunk["usage"]
            if isinstance(chunk.get("timings"), Mapping):
                last_timings_raw = chunk["timings"]
            tokens = _live_total_tokens(chunk)
            if tokens is not None and tokens != live_tokens:
                live_tokens = tokens
                yield UsageProgress(total_tokens=tokens)

            if (choice := _extract_first_choice(chunk)) is None:
                continue
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            yield from _iter_choice_deltas(choice)

        yield StreamDone(
            finish_reason=finish_reason,
            usage=_build_usage_stats(last_usage_raw, last_timings_raw),
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cache_prompt: bool = True,
        extra_body: dict[str, Any] | None = None,
        cancel: StreamCancel | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream a /v1/chat/completions request and yield typed StreamEvents."""
        payload = _build_chat_payload(
            messages,
            model=model,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
            extra_body=extra_body,
        )
        target = self._build_path("/v1/chat/completions")
        body_bytes = json.dumps(payload).encode("utf-8")
        conn = self._open_connection()
        if cancel is not None:
            cancel.attach(conn)

        last_done: StreamDone | None = None
        try:
            if cancel is not None and cancel.is_cancelled:
                yield StreamDone(finish_reason="cancelled", usage=None)
                return

            resp = self._open_sse_response(conn, target, body_bytes)
            for event in self._iter_sse_events(resp, cancel=cancel):
                if isinstance(event, StreamDone):
                    last_done = event
                yield event
        except (OSError, http.client.HTTPException) as exc:
            if cancel is not None and cancel.is_cancelled:
                yield StreamDone(
                    finish_reason="cancelled",
                    usage=last_done.usage if last_done is not None else None,
                )
                return
            raise LlamaConnectionError(
                f"Stream failed for {self.base_url}{target}: {exc}"
            ) from exc
        finally:
            if cancel is not None:
                cancel.detach(conn)
            conn.close()


def fetch_model_props(
    client: LlamaClient,
    server: ServerInfo,
    model_id: str | None,
    models: list[ModelInfo],
) -> ModelProps | None:
    """Fetch model /props and ThinkingCaps without autoloading in router mode."""
    model_info = (
        next((m for m in models if m.id == model_id), None) if model_id else None
    )
    if server.mode == "single":
        try:
            props = client.get_model_props()
            caps = merge_thinking_defaults(props.thinking_caps, model_info)
            return replace(
                props,
                n_ctx=props.n_ctx or server.n_ctx,
                thinking_caps=caps,
                vision=model_vision(props, model_info),
            )
        except LlamaError:
            if server.n_ctx or server.thinking_caps.known or model_info is not None:
                caps = merge_thinking_defaults(server.thinking_caps, model_info)
                return ModelProps(
                    model_id=model_id or "",
                    n_ctx=server.n_ctx,
                    thinking_caps=caps,
                    vision=model_vision(None, model_info),
                )
            return None

    if not model_id:
        return None

    if model_info and model_info.status == "loaded":
        try:
            props = client.get_model_props(model_id, router_mode=True, autoload=False)
            caps = merge_thinking_defaults(props.thinking_caps, model_info)
            return replace(
                props,
                n_ctx=props.n_ctx or model_info.n_ctx,
                thinking_caps=caps,
                vision=model_vision(props, model_info),
            )
        except LlamaError:
            pass

    if model_info is not None:
        return ModelProps(
            model_id=model_id,
            n_ctx=model_info.n_ctx,
            thinking_caps=merge_thinking_defaults(ThinkingCaps(), model_info),
            vision=model_vision(None, model_info),
        )
    return None
