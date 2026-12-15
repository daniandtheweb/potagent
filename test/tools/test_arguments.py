"""Tests for checking tool arguments against a tool's schema."""

from __future__ import annotations

import pytest

from potagent.tools.arguments import ArgumentError, check_arguments

SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "offset": {"type": "integer", "minimum": 1, "default": 1},
        "all": {"type": "boolean", "default": False},
        "mode": {"type": "string", "enum": ["a", "b"]},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    "required": ["path"],
}


def check(args: dict[str, object]) -> dict[str, object]:
    return check_arguments("tool", SCHEMA, args)


def error(args: dict[str, object]) -> str:
    with pytest.raises(ArgumentError) as info:
        check(args)
    return str(info.value)


def test_defaults_are_filled_in_and_unknown_arguments_dropped() -> None:
    assert check({"path": "a", "encoding": "utf-8"}) == {
        "path": "a",
        "offset": 1,
        "all": False,
    }


def test_values_meant_as_the_right_type_are_converted() -> None:
    checked = check({"path": 12, "offset": "3", "all": "false", "mode": None})
    assert checked == {"path": "12", "offset": 3, "all": False}
    assert check({"path": "a", "offset": 2.0, "all": " TRUE "})["all"] is True
    assert check({"path": "a", "offset": 2.0})["offset"] == 2


def test_every_problem_is_listed_with_the_parameters() -> None:
    assert error({"file_path": "a", "offset": "x", "all": "maybe"}) == (
        "Invalid arguments for tool:\n"
        "- path: missing\n"
        "- offset: expected an integer, got 'x'\n"
        "- all: expected true or false, got 'maybe'\n"
        "Unknown arguments: file_path\n"
        "Parameters: path (string, required), offset (integer), all (boolean), "
        "mode (string), items (array)"
    )


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        ({"path": ["a"]}, "- path: expected a string, got ['a']"),
        ({"path": "a", "offset": True}, "- offset: expected an integer, got True"),
        ({"path": "a", "offset": 0}, "- offset: must be 1 or more, got 0"),
        ({"path": "a", "mode": "c"}, "- mode: 'c' is not one of: a, b"),
        ({"path": "a", "items": [{}]}, "- items[0].name: missing"),
        ({"path": "a", "items": ["x"]}, "- items[0]: expected an object, got 'x'"),
    ],
)
def test_wrong_values_are_refused(args: dict[str, object], problem: str) -> None:
    assert problem in error(args)


def test_long_values_are_shortened_in_errors() -> None:
    assert "got '" + "x" * 56 + "..." in error({"path": "a", "offset": "x" * 100})
