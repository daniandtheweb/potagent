"""Checking a tool call's arguments against the tool's JSON Schema."""

from __future__ import annotations

from typing import Any

# Each JSON type the tools use: its Python type and how an error names it
_TYPES: dict[str, tuple[type, str]] = {
    "string": (str, "a string"),
    "integer": (int, "an integer"),
    "boolean": (bool, "true or false"),
    "array": (list, "a list"),
    "object": (dict, "an object"),
}


class ArgumentError(ValueError):
    """Raised when a tool call's arguments don't fit the tool's schema."""


def _shown(value: Any) -> str:
    """A value as it appears in an error, short."""
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _coerce(kind: str | None, value: Any) -> Any:
    """The value in the schema's type when it was clearly meant as one.

    Small models often send "10" for 10 or "false" for false.
    """
    if isinstance(value, bool):
        return value
    if kind == "string" and isinstance(value, (int, float)):
        return str(value)
    if kind == "integer":
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
    if kind == "boolean" and isinstance(value, str):
        return {"true": True, "false": False}.get(value.strip().lower(), value)
    return value


def _convert(
    schema: dict[str, Any], value: Any, where: str, problems: list[str]
) -> Any:
    """The value as the schema wants it, or None after adding a problem."""
    kind = schema.get("type")
    value = _coerce(kind, value)
    if kind in _TYPES:
        python_type, kind_name = _TYPES[kind]
        # bool is an int in Python, but true is no integer
        if not isinstance(value, python_type) or (
            python_type is int and isinstance(value, bool)
        ):
            problems.append(f"{where}: expected {kind_name}, got {_shown(value)}")
            return None
    if "enum" in schema and value not in schema["enum"]:
        options = ", ".join(str(option) for option in schema["enum"])
        problems.append(f"{where}: {_shown(value)} is not one of: {options}")
        return None
    if "minimum" in schema and value < schema["minimum"]:
        problems.append(f"{where}: must be {schema['minimum']} or more, got {value}")
        return None
    if kind == "array" and "items" in schema:
        return [
            _convert(schema["items"], item, f"{where}[{index}]", problems)
            for index, item in enumerate(value)
        ]
    if kind == "object":
        return _check_object(schema, value, where, problems)
    return value


def _check_object(
    schema: dict[str, Any], value: dict[str, Any], where: str, problems: list[str]
) -> dict[str, Any]:
    """The object's known properties, converted, with the schema's defaults."""
    properties: dict[str, Any] = schema.get("properties", {})
    prefix = f"{where}." if where else ""
    checked: dict[str, Any] = {}
    for key, prop in properties.items():
        if value.get(key) is not None:
            checked[key] = _convert(prop, value[key], prefix + key, problems)
        elif key in schema.get("required", ()):
            problems.append(f"{prefix}{key}: missing")
        elif "default" in prop:
            checked[key] = prop["default"]
    return checked


def _signature(schema: dict[str, Any]) -> str:
    """The parameters in one line: "path (string, required), offset (integer)"."""
    required = schema.get("required", ())
    parts = []
    for key, prop in schema.get("properties", {}).items():
        details = [prop.get("type", "any")]
        if key in required:
            details.append("required")
        parts.append(f"{key} ({', '.join(details)})")
    return ", ".join(parts)


def check_arguments(
    name: str, schema: dict[str, Any], args: dict[str, Any]
) -> dict[str, Any]:
    """The arguments as the tool's schema describes them.

    Known arguments are converted to their types and missing optional ones
    get their defaults; unknown ones are dropped. ArgumentError lists every
    problem, the unknown arguments, and the parameters the tool takes.
    """
    problems: list[str] = []
    checked = _check_object(schema, args, "", problems)
    if not problems:
        return checked
    lines = [f"Invalid arguments for {name}:", *(f"- {p}" for p in problems)]
    unknown = [key for key in args if key not in schema.get("properties", {})]
    if unknown:
        lines.append(f"Unknown arguments: {', '.join(unknown)}")
    lines.append(f"Parameters: {_signature(schema)}")
    raise ArgumentError("\n".join(lines))
