"""Tests for skills in the TUI: /skill:name, /reload, completions and /help."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from potagent.config import Config
from potagent.images import ImageAttachment
from potagent.providers.llamacpp.client import LlamaClient
from potagent.tui.app import InlineTUI
from potagent.tui.commands import handle_slash
from potagent.tui.completions import accepted_text, argument_hint, get_completions
from potagent.tui.sessions import prompt_text_for_node
from potagent.ui.ansi import strip_ansi
from potagent.ui.prompt import image_chip
from test.providers.llamacpp.test_client import _mock_server
from test.tui.helpers import record_panels

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def _write_skill(folder: Path, frontmatter: str, body: str = "Skill body.") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(f"---\n{frontmatter}\n---\n{body}\n", encoding="utf-8")
    return path


def _make_tui(url: str, workspace: Path, user_skills: Path | None = None) -> InlineTUI:
    client = LlamaClient(url)
    return InlineTUI(
        config=Config(server_url=url, workspace=workspace, user_skills_dir=user_skills),
        client=client,
        server=client.detect_server(),
        models=client.list_models(),
        active_model="qwen-local",
        n_ctx=16384,
        out=io.StringIO(),
        size_fn=lambda: (100, 30),
        clipboard_fn=lambda _t: None,
    )


def _plain_chat(tui: InlineTUI) -> str:
    return "\n".join(strip_ansi(e.text) for e in tui._chat_entries)


def _no_keys() -> tuple[str, str]:
    return ("eof", "")


def test_skill_command_sends_the_skill_but_shows_the_command(tmp_path: Path) -> None:
    skills = tmp_path / ".agents" / "skills"
    _write_skill(skills / "demo", "name: demo\ndescription: Demo skill.")
    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, tmp_path)
        tui._run_stream_turn("/skill:demo fix it", poll_stdin=False)

        sent = tui.messages[0]
        assert sent["role"] == "user"
        assert sent["content"].startswith('<skill name="demo"')
        assert sent["content"].endswith("</skill>\n\nfix it")
        user_entries = [e for e in tui._chat_entries if e.kind == "user"]
        assert [e.text for e in user_entries] == ["/skill:demo fix it"]


def test_unknown_skill_shows_an_error_and_sends_nothing(tmp_path: Path) -> None:
    with _mock_server("single") as (url, state):
        tui = _make_tui(url, tmp_path)
        tui._run_stream_turn("/skill:nope", poll_stdin=False)
        assert tui.messages == []
        assert not any("chat/completions" in req[1] for req in state.requests)
        assert "Unknown skill 'nope'." in _plain_chat(tui)


def test_skill_command_is_not_run_as_a_slash_command(tmp_path: Path) -> None:
    _write_skill(tmp_path / ".agents" / "skills" / "demo", "description: Demo.")
    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, tmp_path)
        tui._submit_prompt("/skill:demo", _no_keys, poll_stdin=False)
        assert "Unknown command" not in _plain_chat(tui)
        assert tui.messages[0]["content"].startswith('<skill name="demo"')


def test_skills_are_listed_in_the_system_prompt(tmp_path: Path) -> None:
    user = tmp_path / "user-skills"
    _write_skill(user / "mine", "name: mine\ndescription: My own skill.")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, workspace, user)
        prompt = tui._implicit_system_prompt()
        assert prompt is not None
        assert "# Skills" in prompt
        assert "- mine: My own skill." in prompt
        tui._tools_enabled = False
        assert tui._implicit_system_prompt() is None


def test_reload_rescans_and_reports_warnings(tmp_path: Path) -> None:
    skills = tmp_path / ".agents" / "skills"
    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, tmp_path)
        assert tui._skills.skills == ()

        _write_skill(skills / "one", "description: First.")
        broken = _write_skill(skills / "two", "name: two")
        assert handle_slash(tui, "/reload", _no_keys) is True

        assert [s.name for s in tui._skills.skills] == ["one"]
        chat = _plain_chat(tui)
        assert "Reloaded 1 skill." in chat
        assert f"Skill {broken}: skipped, it has no description" in chat


def test_startup_shows_skill_warnings(tmp_path: Path) -> None:
    _write_skill(tmp_path / ".agents" / "skills" / "bad", "name: Bad")
    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, tmp_path)
        tui._key_reader = lambda: ("ctrl+d", "")
        tui.run()
        assert "skipped" in _plain_chat(tui)


def test_skill_completions(tmp_path: Path) -> None:
    _write_skill(tmp_path / "s" / "deploy", "description: Ship it.")
    _write_skill(tmp_path / "s" / "debug", "description: Find bugs.")
    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, tmp_path, tmp_path / "s")
        skills = tui._skills.skills

    def complete(text: str) -> list[str]:
        items = get_completions(text, models=[], router_mode=False, skills=skills)
        return [item.insert_text for item in items]

    assert "/skill:" in complete("/sk")
    assert complete("/skill:") == ["/skill:debug", "/skill:deploy"]
    assert complete("/skill:dep") == ["/skill:deploy"]
    assert complete("/skill:deploy now") == []
    items = get_completions("/skill:de", models=[], router_mode=False, skills=skills)
    assert items[1].detail == "Ship it."
    # Tab goes on from "/skill:" to the names, and from a name to its request
    assert accepted_text(get_completions("/sk", models=[], router_mode=False)[0]) == (
        "/skill:"
    )
    assert accepted_text(items[1]) == "/skill:deploy "
    assert argument_hint("/skill:deploy ") == "[request]"


def test_help_lists_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_skill(
        tmp_path / "s" / "manual",
        "description: Only by hand.\ndisable-model-invocation: true",
    )
    shown = record_panels(monkeypatch)
    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, tmp_path, tmp_path / "s")
        handle_slash(tui, "/help", _no_keys)
    _title, body = shown[0]
    assert "/reload" in body
    assert "/skill:" in body
    assert "Skills" in body
    assert "manual  Only by hand. • only with /skill:" in body


def test_recalled_skill_prompt_reads_as_the_command_with_its_images(
    tmp_path: Path,
) -> None:
    _write_skill(tmp_path / ".agents" / "skills" / "demo", "description: Demo.")
    with _mock_server("single") as (url, _state):
        tui = _make_tui(url, tmp_path)
        tui._images[1] = ImageAttachment.from_bytes("image/png", PNG)
        prompt = f"/skill:demo look at {image_chip(1)}"
        tui._run_stream_turn(prompt, poll_stdin=False)

        content = tui.messages[0]["content"]
        assert isinstance(content, list)
        assert content[0]["text"].startswith('<skill name="demo"')
        user_node = next(n for n in tui._tree.nodes.values() if n.kind == "user")
        assert user_node.user_text == "/skill:demo look at [Image #1]"
        assert prompt_text_for_node(tui, user_node) == prompt
