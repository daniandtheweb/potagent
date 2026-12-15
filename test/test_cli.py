"""Tests for potagent.cli argument parsing, resume validation, and dispatch."""

from __future__ import annotations

from pathlib import Path

import pytest

from potagent.cli import main
from potagent.providers.llamacpp.client import LlamaClient
from potagent.providers.types import (
    LlamaConnectionError,
    ModelInfo,
    ServerInfo,
)
from test.providers.llamacpp.test_client import _mock_server


def test_cli_models_and_one_shot_prompt(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    bak_cfg = home / "config" / "config.toml.bak"
    bak_agents = home / "config" / "AGENTS.md.bak"
    bak_agents.parent.mkdir(parents=True, exist_ok=True)
    bak_agents.write_text("tampered", encoding="utf-8")

    with _mock_server("router") as (url, _state):
        rc = main(["--url", url, "--models"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "llama-server (router)" in out
        assert "model-a" in out
        assert "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M" in out
        # Normal startup creates config.toml.bak; AGENTS.md.bak is no longer
        # refreshed, and the one-shot prompt-v2 migration marker is written.
        assert bak_cfg.is_file()
        assert bak_agents.read_text(encoding="utf-8") == "tampered"
        assert (home / "config" / ".migrated-prompt-v2").is_file()

        rc = main(
            [
                "--url",
                url,
                "-m",
                "model-a",
                "-p",
                "hi",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "[thinking] Let me think." in out
        assert "Hello world!" in out
        assert "30 / 32,768 ctx" in out
        assert "pp 120.5 tok/s" in out
        assert "tg 55.2 tok/s" in out or "tg 55.3 tok/s" in out
        assert "s]" in out


def test_cli_autosave_continue_resume_and_exit_hint(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    ws = Path(str(tmp_path)) / "repo"
    ws.mkdir()
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    with _mock_server("router") as (url, state):
        assert (
            main(["--url", url, "-d", str(ws), "-m", "model-a", "-p", "Turn one"]) == 0
        )
        capsys.readouterr()

        # -c resumes Turn one seamlessly and sends previous messages on Turn two.
        rc = main(
            ["--url", url, "-d", str(ws), "-m", "model-a", "-c", "-p", "Turn two"]
        )
        assert rc == 0
        capsys.readouterr()

        post_chats = [
            r
            for r in state.requests
            if r[0] == "POST" and r[1] == "/v1/chat/completions"
        ]
        last_msgs = post_chats[-1][3]["messages"]
        assert [
            m["content"] for m in last_msgs if m["role"] in ("user", "assistant")
        ] == [
            "Turn one",
            "Hello world!",
            "Turn two",
        ]

        # Resolve saved session ID and verify -r <prefix> -p works too.
        from potagent.sessions import list_sessions

        saved = list_sessions(home / "data" / "sessions", workspace=ws)
        assert len(saved) == 1
        sid = saved[0].id
        assert saved[0].turn_count == 2

        rc = main(
            [
                "--url",
                url,
                "-d",
                str(ws),
                "-m",
                "model-a",
                "-r",
                sid[:8],
                "-p",
                "Turn three",
            ]
        )
        assert rc == 0
        capsys.readouterr()
        saved = list_sessions(home / "data" / "sessions", workspace=ws)
        assert saved[0].turn_count == 3

        # Interactive TUI prints Claude-style exit hint when saved_session_id set.
        from potagent.tui.app import InlineTUI

        def _fake_run(self: InlineTUI) -> None:
            assert self._session is not None
            self._session._prepare_write()

        monkeypatch.setattr(InlineTUI, "run", _fake_run)
        assert main(["--url", url, "-d", str(ws), "-m", "model-a"]) == 0
        exit_out = capsys.readouterr().out
        assert "Resume this session with:" in exit_out
        assert "potagent --resume " in exit_out


def test_main_resume_validation_errors(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    assert main(["-d", str(ws), "-c", "-r", "abc"]) == 1
    assert "Cannot pass both --continue and --resume." in capsys.readouterr().err

    assert main(["-d", str(ws), "-c"]) == 1
    assert "No saved session found for this workspace." in capsys.readouterr().err

    assert main(["-d", str(ws), "-r", "-p", "hi"]) == 1
    assert (
        "--resume requires a session ID when used with --prompt."
        in capsys.readouterr().err
    )

    assert main(["-d", str(ws), "-r", "does-not-exist"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_main_connection_errors(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    def _refuse(self: LlamaClient) -> ServerInfo:
        raise LlamaConnectionError("refused")

    monkeypatch.setattr(LlamaClient, "detect_server", _refuse)

    for argv in (
        ["-d", str(ws), "--models"],
        ["-d", str(ws), "-p", "hi"],
        ["-d", str(ws)],
    ):
        assert main(argv) == 1
        assert "Cannot reach llama-server" in capsys.readouterr().err


def test_main_disable_flag_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    captured: list[object] = []

    def _fake_prompt(
        cfg: object, prompt: str, loaded_session: object, image_paths: object = ()
    ) -> int:
        captured.append((cfg, prompt, loaded_session))
        return 0

    monkeypatch.setattr("potagent.cli._run_prompt_command", _fake_prompt)
    rc = main(
        [
            "-d",
            str(ws),
            "--no-reasoning",
            "--no-tools",
            "--no-web",
            "--no-auto-compact",
            "--read-only",
            "-p",
            "hi",
        ]
    )
    assert rc == 0
    assert len(captured) == 1
    cfg, prompt, loaded_session = captured[0]  # type: ignore[misc]
    assert prompt == "hi"
    assert loaded_session is None
    assert cfg.show_reasoning is False  # type: ignore[attr-defined]
    assert cfg.enable_tools is False  # type: ignore[attr-defined]
    assert cfg.enable_web is False  # type: ignore[attr-defined]
    assert cfg.auto_compact is False  # type: ignore[attr-defined]
    assert cfg.read_only is True  # type: ignore[attr-defined]


def test_main_tui_bare_resume_and_ambiguous_router_models(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    from potagent.tui.app import InlineTUI

    home = Path(str(tmp_path)) / "pota_home"
    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    monkeypatch.setattr(
        LlamaClient,
        "detect_server",
        lambda _self: ServerInfo(mode="router"),
    )
    monkeypatch.setattr(
        LlamaClient,
        "list_models",
        lambda _self: [
            ModelInfo(id="m1", status="unloaded"),
            ModelInfo(id="m2", status="unloaded"),
        ],
    )

    init_kwargs: dict[str, object] = {}

    class _FakeTUI:
        def __init__(self, **kwargs: object) -> None:
            init_kwargs.update(kwargs)
            self.saved_session_id = None

        def run(self) -> None:
            pass

    monkeypatch.setattr("potagent.tui.app.InlineTUI", _FakeTUI)
    assert InlineTUI is not _FakeTUI
    assert main(["-d", str(ws), "-r"]) == 0
    assert init_kwargs["open_resume_on_start"] is True
    assert init_kwargs["active_model"] is None


def test_main_invalid_workspace_dir(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    missing = Path(str(tmp_path)) / "missing"
    assert main(["-d", str(missing), "--models"]) == 1
    assert "Workspace directory not found:" in capsys.readouterr().err

    not_a_dir = Path(str(tmp_path)) / "a_file.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    assert main(["-d", str(not_a_dir), "--models"]) == 1
    assert "Workspace path is not a directory:" in capsys.readouterr().err


def test_main_invalid_config_file(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    cfg_file = home / "config" / "config.toml"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text("[server\nurl = ", encoding="utf-8")
    assert main(["-d", str(ws), "--models"]) == 1
    assert "Error loading config:" in capsys.readouterr().err

    cfg_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("POTAGENT_TEMPERATURE", "not-a-number")
    assert main(["-d", str(ws), "--models"]) == 1
    assert "Error loading config:" in capsys.readouterr().err


def test_main_tui_non_tty_returns_clean_error(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    with _mock_server("router") as (url, _state):
        rc = main(["--url", url, "-d", str(ws), "-m", "model-a"])
    assert rc == 1
    assert "Interactive TUI requires a TTY" in capsys.readouterr().err


def test_main_image_flag_validation(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    home = Path(str(tmp_path)) / "pota_home"
    ws = Path(str(tmp_path)) / "ws"
    ws.mkdir()
    monkeypatch.setenv("POTAGENT_HOME", str(home))

    with pytest.raises(SystemExit):
        main(["-d", str(ws), "-i", "shot.png"])
    assert "-i/--image requires -p/--prompt" in capsys.readouterr().err

    # A bad image fails before the server is contacted.
    assert main(["-d", str(ws), "-p", "hi", "-i", str(ws / "missing.png")]) == 1
    assert "Image not found" in capsys.readouterr().err
