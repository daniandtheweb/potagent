"""Shared LLM provider error, cancellation, capability, and model metadata types."""

from __future__ import annotations

import contextlib
import http.client
import socket
import threading
from dataclasses import dataclass, field
from typing import Any, Literal


class LlamaError(Exception):
    """Base error for llama-server client failures."""


class LlamaConnectionError(LlamaError):
    """Raised when connecting to or reading from llama-server fails."""


class LlamaAPIError(LlamaError):
    """Raised when llama-server returns a 4xx/5xx HTTP response."""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        self.status_code = status_code
        self.message = message
        self.body = body
        super().__init__(f"HTTP {status_code}: {message}")


class StreamCancel:
    """Thread-safe cancellation token that aborts an active HTTP SSE stream."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def attach(self, conn: http.client.HTTPConnection) -> None:
        """Bind an open HTTPConnection so cancel() can close its socket."""
        should_close = False
        with self._lock:
            if self._event.is_set():
                should_close = True
            else:
                self._conn = conn
        if should_close:
            self._close_conn(conn)

    def detach(self, conn: http.client.HTTPConnection | None = None) -> None:
        """Clear attached connection reference once a stream finishes."""
        with self._lock:
            if conn is None or self._conn is conn:
                self._conn = None

    def cancel(self) -> None:
        """Signal cancellation and force-close any attached connection."""
        with self._lock:
            self._event.set()
            conn = self._conn
            self._conn = None
        if conn is not None:
            self._close_conn(conn)

    @staticmethod
    def _close_conn(conn: http.client.HTTPConnection) -> None:
        sock = getattr(conn, "sock", None)
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            conn.close()


@dataclass(frozen=True, slots=True)
class ThinkingCaps:
    """Thinking capabilities detected from an LLM server."""

    known: bool = False
    supports_thinking: bool | None = None
    supports_reasoning_effort: bool | None = None
    supports_preserve_reasoning: bool | None = None
    effort_levels: tuple[str, ...] = ()
    effort_rejected: tuple[str, ...] = ()
    default_enabled: bool | None = None
    default_effort: str | None = None
    default_preserve: bool | None = None


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Model metadata returned by GET /models or GET /v1/models."""

    id: str
    status: str = "loaded"
    n_ctx: int | None = None
    input_modalities: tuple[str, ...] = ("text",)
    failed: bool = False
    default_chat_template_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ServerInfo:
    """Detected server mode and top-level metadata."""

    mode: Literal["single", "router"]
    active_model: str | None = None
    n_ctx: int | None = None
    thinking_caps: ThinkingCaps = field(default_factory=ThinkingCaps)
    provider: str = "llama-server"

    @property
    def display_label(self) -> str:
        """Human-readable server description for banners, pickers, and CLI."""
        return f"{self.provider} (router)" if self.mode == "router" else self.provider


@dataclass(frozen=True, slots=True)
class ModelProps:
    """Model properties returned by GET /props."""

    model_id: str
    n_ctx: int | None = None
    total_slots: int | None = None
    model_path: str = ""
    thinking_caps: ThinkingCaps = field(default_factory=ThinkingCaps)
    # Whether the model takes images; None when the server does not say
    vision: bool | None = None
