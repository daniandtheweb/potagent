"""Tests for potagent.skills: parsing, discovery, the prompt list and /skill:."""

from __future__ import annotations

from pathlib import Path

import pytest

from potagent.skills import (
    Skill,
    SkillError,
    SkillScan,
    collapse_skill_block,
    expand_skill_command,
    is_skill_command,
    load_skills,
    parse_frontmatter,
    skill_dirs,
    skills_prompt_section,
)


def _write_skill(folder: Path, frontmatter: str, body: str = "Do the thing.") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(f"---\n{frontmatter}\n---\n\n{body}\n", encoding="utf-8")
    return path


def test_parse_frontmatter_reads_the_yaml_skills_use() -> None:
    text = "\n".join(
        [
            "\N{BYTE ORDER MARK}---",
            "# a comment",
            "name: pdf-tools",
            "description: >-",
            "  Extract text",
            "  from PDFs.",
            "",
            "  Second paragraph.",
            "literal: |",
            "  line one",
            "  line two",
            "single: 'it''s'",
            'double: "say \\"hi\\"\\n"',
            "plain: first part",
            "  continues here # trailing comment",
            "metadata:",
            "  author: someone",
            "allowed-tools:",
            "  - read_file",
            "empty:",
            "---",
            "",
            "# Body",
        ]
    )
    fields, body = parse_frontmatter(text)
    assert fields == {
        "name": "pdf-tools",
        "description": "Extract text from PDFs.\nSecond paragraph.",
        "literal": "line one\nline two",
        "single": "it's",
        "double": 'say "hi"\n',
        "plain": "first part continues here",
        "metadata": None,
        "allowed-tools": None,
        "empty": "",
    }
    assert body == "# Body"


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("name: x\n", "does not start"),
        ("---\nname: x\n", "no closing"),
        ("---\njust words\n---\n", "not a 'key: value' line"),
        ("---\ndescription: 'open\n---\n", "no closing quote"),
    ],
)
def test_parse_frontmatter_rejects_broken_files(text: str, problem: str) -> None:
    with pytest.raises(SkillError, match=problem):
        parse_frontmatter(text)


def test_load_skills_finds_skill_folders_and_skips_bad_ones(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    good = _write_skill(root / "good", "name: good\ndescription: Use it.")
    # A folder name stands in for a missing name, nested folders are searched
    nested = _write_skill(root / "group" / "nested", "description: Nested.")
    manual = _write_skill(
        root / "manual",
        "name: manual\ndescription: By hand.\ndisable-model-invocation: true",
    )
    # Files inside a skill are never skills of their own
    _write_skill(root / "good" / "references" / "inner", "description: No.")
    _write_skill(root / ".hidden", "name: hidden\ndescription: No.")
    no_description = _write_skill(root / "nodesc", "name: nodesc")
    bad_name = _write_skill(root / "badname", "name: Bad Name\ndescription: x")
    broken = root / "broken" / "SKILL.md"
    broken.parent.mkdir()
    broken.write_text("no frontmatter", encoding="utf-8")

    scan = load_skills([root, tmp_path / "missing"])

    assert scan.skills == (
        Skill("good", "Use it.", good),
        Skill("nested", "Nested.", nested),
        Skill("manual", "By hand.", manual, model_invocable=False),
    )
    assert scan.find("good") is not None
    assert scan.find("nope") is None
    assert len(scan.warnings) == 3
    assert any(
        str(no_description) in w and "no description" in w for w in scan.warnings
    )
    assert any(str(bad_name) in w and "'Bad Name'" in w for w in scan.warnings)
    assert any(str(broken) in w for w in scan.warnings)


def test_load_skills_first_name_wins_and_symlinks_load_once(tmp_path: Path) -> None:
    user = tmp_path / "user"
    project = tmp_path / "project"
    first = _write_skill(user / "deploy", "name: deploy\ndescription: Mine.")
    second = _write_skill(project / "deploy", "name: deploy\ndescription: Theirs.")
    (project / "linked").symlink_to(user / "deploy")

    scan = load_skills([user, project])

    assert scan.skills == (Skill("deploy", "Mine.", first),)
    # The symlink reaches the same file and is skipped without a warning
    assert len(scan.warnings) == 1
    assert str(second) in scan.warnings[0]
    assert str(first) in scan.warnings[0]


def test_load_skills_warns_about_long_descriptions_but_keeps_them(
    tmp_path: Path,
) -> None:
    _write_skill(tmp_path / "long", f"name: long\ndescription: {'x' * 1100}")
    scan = load_skills([tmp_path])
    assert [s.name for s in scan.skills] == ["long"]
    assert "longer than 1024" in scan.warnings[0]


def test_skill_dirs_walk_up_to_the_git_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    workspace = repo / "packages" / "app"
    workspace.mkdir(parents=True)
    (repo / ".git").mkdir()
    user = tmp_path / "home" / ".agents" / "skills"

    assert skill_dirs(workspace, user) == [
        user,
        workspace / ".agents" / "skills",
        repo / "packages" / ".agents" / "skills",
        repo / ".agents" / "skills",
    ]


def test_skill_dirs_outside_git_use_only_the_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    assert skill_dirs(workspace, None) == [workspace / ".agents" / "skills"]


def test_skills_prompt_section_lists_only_model_invocable_skills(
    tmp_path: Path,
) -> None:
    auto = Skill("auto", "Picked by the model.", tmp_path / "auto" / "SKILL.md")
    manual = Skill("manual", "Hidden.", tmp_path / "m" / "SKILL.md", False)

    section = skills_prompt_section([auto, manual])

    assert section is not None
    assert section.startswith("# Skills\n")
    assert "read_file" in section
    assert f"- auto: Picked by the model. ({auto.path})" in section
    assert "manual" not in section
    assert skills_prompt_section([manual]) is None
    assert skills_prompt_section([]) is None


def test_expand_skill_command_sends_the_body_then_the_request(
    tmp_path: Path,
) -> None:
    path = _write_skill(
        tmp_path / "demo",
        "name: demo\ndescription: Demo.\ndisable-model-invocation: true",
        body="Run scripts/go.sh.",
    )
    scan = load_skills([tmp_path])

    expanded = expand_skill_command("/skill:demo  fix the build\nplease", scan)

    assert expanded == (
        f'<skill name="demo" location="{path}">\n'
        f"Paths in this skill are relative to {path.parent}.\n\n"
        "Run scripts/go.sh.\n"
        "</skill>\n\n"
        "fix the build\nplease"
    )
    # No request: only the block. Edits after the scan are picked up.
    path.write_text("---\nname: demo\ndescription: Demo.\n---\nNew body.\n")
    assert expand_skill_command("/skill:DEMO", scan).endswith("New body.\n</skill>")
    assert expand_skill_command("plain prompt", scan) == "plain prompt"


def test_expand_skill_command_errors(tmp_path: Path) -> None:
    path = _write_skill(tmp_path / "demo", "name: demo\ndescription: Demo.")
    scan = load_skills([tmp_path])
    with pytest.raises(SkillError, match="Unknown skill 'nope'"):
        expand_skill_command("/skill:nope do it", scan)
    with pytest.raises(SkillError, match="Name a skill"):
        expand_skill_command("/skill:", SkillScan())
    path.unlink()
    with pytest.raises(SkillError, match="Could not read the skill 'demo'"):
        expand_skill_command("/skill:demo", scan)


def test_is_skill_command() -> None:
    assert is_skill_command("/skill:demo")
    assert not is_skill_command("/skills")
    assert not is_skill_command("use /skill:demo")


def test_collapse_skill_block_gives_back_the_command(tmp_path: Path) -> None:
    _write_skill(tmp_path / "demo", "name: demo\ndescription: Demo.")
    scan = load_skills([tmp_path])

    sent = expand_skill_command("/skill:demo fix it", scan)
    assert collapse_skill_block(sent) == "/skill:demo fix it"
    assert collapse_skill_block(expand_skill_command("/skill:demo", scan)) == (
        "/skill:demo"
    )
    assert collapse_skill_block("plain text") == "plain text"


def test_expand_skill_command_escapes_the_location(tmp_path: Path) -> None:
    path = _write_skill(tmp_path / 'odd "dir"' / "demo", "description: Demo.")
    scan = load_skills([tmp_path])
    sent = expand_skill_command("/skill:demo go", scan)
    assert 'location="' + str(path).replace('"', "&quot;") + '"' in sent
    assert collapse_skill_block(sent) == "/skill:demo go"
