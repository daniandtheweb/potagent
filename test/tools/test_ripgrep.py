"""Tests for running ripgrep."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

import pytest

from potagent.tools.search.ripgrep import find_rg, stream_rg

RG = find_rg()
pytestmark = pytest.mark.skipif(RG is None, reason="ripgrep is not installed")


@pytest.fixture
def rg() -> str:
    assert RG is not None
    return RG


def test_stream_records(tmp_path: Path, rg: str) -> None:
    for name in ("a.txt", "b.txt", "with\nnewline.txt"):
        (tmp_path / name).write_text("x")
    found = list(stream_rg(rg, ["--files", "--null"], tmp_path, separator=b"\0"))
    assert sorted(found) == ["a.txt", "b.txt", "with\nnewline.txt"]


def test_no_results_is_not_an_error(tmp_path: Path, rg: str) -> None:
    (tmp_path / "a.txt").write_text("x")
    assert list(stream_rg(rg, ["--files", "--glob=*.py"], tmp_path)) == []


def test_invalid_glob_raises_rg_message(tmp_path: Path, rg: str) -> None:
    with pytest.raises(ValueError, match=re.escape("error parsing glob 'src/{a'")):
        list(stream_rg(rg, ["--files", "--glob=src/{a"], tmp_path))


def test_stopping_early_kills_rg(tmp_path: Path, rg: str) -> None:
    for i in range(2_000):
        (tmp_path / f"f{i}.txt").write_text("x")
    records = stream_rg(rg, ["--files"], tmp_path)
    assert next(records).endswith(".txt")
    # Closing the generator must not hang or raise
    records.close()


def test_cancel_stops_a_running_search(tmp_path: Path, rg: str) -> None:
    # Reading a named pipe that nobody writes to blocks forever, so only the
    # cancel can end this search.
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    cancelled = threading.Event()
    threading.Timer(0.2, cancelled.set).start()

    start = time.monotonic()
    found = list(
        stream_rg(rg, ["x", str(fifo)], tmp_path, is_cancelled=cancelled.is_set)
    )
    assert found == []
    assert time.monotonic() - start < 3
