"""Streaming partial-JSON parser and tool-argument formatting helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_PENDING = object()
_PARSE_FAILED = object()
# Arguments nested deeper than this are shown raw instead of being parsed:
# a model stuck emitting "[[[[..." must not overflow the interpreter stack.
_MAX_NESTING_DEPTH = 64
# Lone UTF-16 surrogates (from escapes like a high surrogate with no low half)
# are valid in a Python str but cannot be encoded when written to the terminal.
_LONE_SURROGATE_RE = re.compile(f"[{chr(0xD800)}-{chr(0xDFFF)}]")
_REPLACEMENT_CHAR = chr(0xFFFD)
_NUMBER_PREFIX_RE = re.compile(r"-?(?:0|[1-9]\d*)?(?:\.\d*)?(?:[eE][+-]?\d*)?")


@dataclass(frozen=True, slots=True)
class _RawToken:
    text: str


class _PartialJsonError(Exception):
    pass


class _PartialJsonParser:
    """Best-effort parser for streaming partial JSON tool-call arguments."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self.pos = 0
        self.depth = 0

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def parse(self) -> Any:
        self._skip_ws()
        if self.pos >= self.n:
            raise _PartialJsonError("empty")
        val = self._parse_value()
        self._skip_ws()
        if self.pos < self.n:
            raise _PartialJsonError("trailing characters")
        return val

    def _parse_value(self) -> Any:
        self._skip_ws()
        if self.pos >= self.n:
            return _PENDING
        ch = self.text[self.pos]
        if ch in "{[":
            if self.depth >= _MAX_NESTING_DEPTH:
                raise _PartialJsonError("nesting too deep")
            self.depth += 1
            try:
                return self._parse_object() if ch == "{" else self._parse_array()
            finally:
                self.depth -= 1
        if ch == '"':
            return self._parse_string_with_status()[0]
        if ch == "-" or ch.isdigit():
            return self._parse_number()
        if ch in ("t", "f", "n"):
            return self._parse_literal()
        raise _PartialJsonError(f"unexpected {ch!r}")

    def _parse_unicode_escape(self) -> str | None:
        if self.pos + 6 > self.n:
            self.pos = self.n
            return None
        hex4 = self.text[self.pos + 2 : self.pos + 6]
        try:
            code = int(hex4, 16)
        except ValueError as exc:
            raise _PartialJsonError("invalid unicode escape") from exc
        if 0xD800 <= code <= 0xDBFF:
            rem = self.text[self.pos + 6 :]
            if not rem or rem == "\\" or (rem.startswith("\\u") and len(rem) < 6):
                self.pos = self.n
                return None
            if rem.startswith("\\u"):
                try:
                    low = int(rem[2:6], 16)
                except ValueError as exc:
                    raise _PartialJsonError("invalid unicode surrogate") from exc
                if 0xDC00 <= low <= 0xDFFF:
                    cp = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    self.pos += 12
                    return chr(cp)
        self.pos += 6
        return chr(code)

    def _parse_string_with_status(self) -> tuple[str, bool]:
        self.pos += 1  # consume opening '"'
        out: list[str] = []
        escapes = {
            '"': '"',
            "\\": "\\",
            "/": "/",
            "b": "\b",
            "f": "\f",
            "n": "\n",
            "r": "\r",
            "t": "\t",
        }
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch == '"':
                self.pos += 1
                return "".join(out), True
            if ch == "\\":
                if self.pos + 1 >= self.n:
                    self.pos = self.n
                    return "".join(out), False
                esc = self.text[self.pos + 1]
                if esc in escapes:
                    out.append(escapes[esc])
                    self.pos += 2
                    continue
                if esc == "u":
                    decoded = self._parse_unicode_escape()
                    if decoded is None:
                        return "".join(out), False
                    out.append(decoded)
                    continue
                raise _PartialJsonError(f"invalid escape \\{esc}")
            out.append(ch)
            self.pos += 1
        return "".join(out), False

    def _parse_number(self) -> Any:
        start = self.pos
        while self.pos < self.n and self.text[self.pos] in "0123456789+-.eE":
            self.pos += 1
        raw_num = self.text[start : self.pos]
        try:
            return json.loads(raw_num)
        except json.JSONDecodeError as exc:
            if (
                self.pos == self.n
                and raw_num
                and _NUMBER_PREFIX_RE.fullmatch(raw_num) is not None
            ):
                return _RawToken(raw_num)
            raise _PartialJsonError("invalid number") from exc

    def _parse_literal(self) -> Any:
        for kw, val in (("true", True), ("false", False), ("null", None)):
            if self.text.startswith(kw, self.pos):
                self.pos += len(kw)
                return val
            tail = self.text[self.pos :]
            if tail and kw.startswith(tail):
                self.pos = self.n
                return _RawToken(tail)
        raise _PartialJsonError("invalid literal")

    def _parse_object(self) -> dict[str, Any]:
        self.pos += 1  # consume '{'
        obj: dict[str, Any] = {}
        while True:
            self._skip_ws()
            if self.pos >= self.n:
                return obj
            if self.text[self.pos] == "}":
                self.pos += 1
                return obj
            if self.text[self.pos] != '"':
                raise _PartialJsonError("expected object key")
            key, key_closed = self._parse_string_with_status()
            if not key_closed:
                if key:
                    obj[key] = _PENDING
                return obj
            self._skip_ws()
            if self.pos >= self.n:
                obj[key] = _PENDING
                return obj
            if self.text[self.pos] != ":":
                raise _PartialJsonError("expected ':'")
            self.pos += 1
            self._skip_ws()
            if self.pos >= self.n:
                obj[key] = _PENDING
                return obj
            obj[key] = self._parse_value()
            self._skip_ws()
            if self.pos >= self.n:
                return obj
            if self.text[self.pos] == "}":
                self.pos += 1
                return obj
            if self.text[self.pos] == ",":
                self.pos += 1
                continue
            raise _PartialJsonError("expected ',' or '}'")

    def _parse_array(self) -> list[Any]:
        self.pos += 1  # consume '['
        arr: list[Any] = []
        while True:
            self._skip_ws()
            if self.pos >= self.n:
                return arr
            if self.text[self.pos] == "]":
                self.pos += 1
                return arr
            val = self._parse_value()
            if val is not _PENDING:
                arr.append(val)
            self._skip_ws()
            if self.pos >= self.n:
                return arr
            if self.text[self.pos] == "]":
                self.pos += 1
                return arr
            if self.text[self.pos] == ",":
                self.pos += 1
                continue
            raise _PartialJsonError("expected ',' or ']'")


def _exceeds_nesting_depth(value: Any) -> bool:
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        cur, depth = stack.pop()
        if not isinstance(cur, (dict, list)):
            continue
        if depth > _MAX_NESTING_DEPTH:
            return True
        children = cur.values() if isinstance(cur, dict) else cur
        stack.extend((child, depth + 1) for child in children)
    return False


def _parse_partial_json(raw: str) -> tuple[Any, bool]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        pass
    except RecursionError:
        return _PARSE_FAILED, False
    else:
        if _exceeds_nesting_depth(parsed):
            return _PARSE_FAILED, False
        return parsed, False
    try:
        return _PartialJsonParser(raw).parse(), True
    except _PartialJsonError:
        return _PARSE_FAILED, False


def _scrub_surrogates(text: str) -> str:
    return _LONE_SURROGATE_RE.sub(_REPLACEMENT_CHAR, text)


def _sanitize_partial(value: Any) -> Any:
    if value is _PENDING:
        return "…"
    if isinstance(value, _RawToken):
        return value.text
    if isinstance(value, dict):
        return {k: _sanitize_partial(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_partial(v) for v in value]
    return value


def format_tool_args_preview(arguments_raw: str, max_len: int = 72) -> str:
    """Format JSON (complete or streaming partial) arguments into a single line."""
    return _scrub_surrogates(_format_args_preview(arguments_raw, max_len))


def _format_args_preview(arguments_raw: str, max_len: int) -> str:
    raw = arguments_raw.strip()
    if not raw:
        return ""
    parsed, _is_partial = _parse_partial_json(raw)
    if parsed is _PARSE_FAILED:
        compact = " ".join(raw.split())
        if len(compact) <= max_len:
            return compact
        return compact[: max(1, max_len - 1)] + "…"

    if not isinstance(parsed, dict):
        compact = " ".join(str(_sanitize_partial(parsed)).split())
        if len(compact) <= max_len:
            return compact
        return compact[: max(1, max_len - 1)] + "…"

    parts: list[str] = []
    for key, val in parsed.items():
        if val is _PENDING:
            parts.append(f"{key}=…")
        elif isinstance(val, _RawToken):
            parts.append(f"{key}={val.text}")
        elif isinstance(val, str):
            val_clean = " ".join(val.split())
            if len(val_clean) > 32:
                val_clean = val_clean[:29] + "..."
            parts.append(f'{key}="{val_clean}"')
        else:
            parts.append(f"{key}={_sanitize_partial(val)!r}")
    joined = ", ".join(parts)
    if len(joined) <= max_len:
        return joined
    return joined[: max(1, max_len - 1)] + "…"


def format_tool_args_lines(arguments_raw: str) -> list[str]:
    """Format complete or streaming partial JSON arguments into readable lines."""
    return [_scrub_surrogates(ln) for ln in _format_args_lines(arguments_raw)]


def _format_args_lines(arguments_raw: str) -> list[str]:
    raw = arguments_raw.strip()
    if not raw:
        return ["(no arguments)"]
    parsed, is_partial = _parse_partial_json(raw)
    if parsed is _PARSE_FAILED:
        return arguments_raw.splitlines() or [arguments_raw]

    if not isinstance(parsed, dict):
        return json.dumps(
            _sanitize_partial(parsed), indent=2, ensure_ascii=False
        ).splitlines()
    if not parsed:
        return ["…"] if is_partial else ["(no arguments)"]

    lines: list[str] = []
    for key, val in parsed.items():
        if val is _PENDING:
            lines.append(f"{key}:")
        elif isinstance(val, _RawToken):
            lines.append(f"{key}: {val.text}")
        elif isinstance(val, str):
            if "\n" in val or "\r" in val or len(val) > 100:
                lines.append(f"{key}:")
                sub = val.splitlines()
                lines.extend(f"  {ln}" for ln in sub) if sub else lines.append("  ")
            else:
                lines.append(f"{key}: {val}")
        else:
            clean = _sanitize_partial(val)
            compact = json.dumps(clean, ensure_ascii=False)
            if len(compact) > 100:
                lines.append(f"{key}:")
                pretty = json.dumps(clean, indent=2, ensure_ascii=False)
                lines.extend(f"  {ln}" for ln in pretty.splitlines())
            else:
                lines.append(f"{key}: {compact}")
    return lines
