"""
Agent Skills (https://agentskills.io/specification): folders holding a
SKILL.md file with instructions for one kind of task.

The system prompt lists each skill's name, description and path, and the
model reads the SKILL.md with read_file when a task matches. The user can
also send a skill's instructions with "/skill:name request".
"""

from __future__ import annotations

import html
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from potagent.paths import find_git_root

SKILL_FILE = "SKILL.md"
SKILL_COMMAND = "/skill:"

# Limits from the Agent Skills specification
MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024

# Deep enough for skills grouped in folders, shallow enough that a skills
# folder pointing somewhere huge doesn't stall startup.
MAX_SEARCH_DEPTH = 6

_NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SKIPPED_FOLDERS = {"node_modules", "__pycache__"}
# The block expand_skill_command puts before the request
_SKILL_BLOCK = re.compile(
    r'<skill name="([^"]*)" location="[^"]*">\n.*?\n</skill>(?:\n\n)?', re.DOTALL
)
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "/": "/"}


class SkillError(ValueError):
    """A skill that can't be found, read or used."""


@dataclass(frozen=True, slots=True)
class Skill:
    """One skill: its SKILL.md and what its frontmatter says about it."""

    name: str
    description: str
    path: Path
    # False for skills the user wants to run only with /skill:name
    model_invocable: bool = True

    @property
    def base_dir(self) -> Path:
        """The skill's folder, where its relative paths start."""
        return self.path.parent


@dataclass(frozen=True, slots=True)
class SkillScan:
    """The skills found by one scan, and why others were left out."""

    skills: tuple[Skill, ...] = ()
    warnings: tuple[str, ...] = ()

    def find(self, name: str) -> Skill | None:
        """The skill called name, or None."""
        return next((s for s in self.skills if s.name == name), None)


def skill_dirs(workspace: Path, user_dir: Path | None) -> list[Path]:
    """
    The folders searched for skills, in order of precedence: the user's
    own, then .agents/skills in the workspace and in each folder above it
    up to the git root. Outside a git repository only the workspace's own
    folder is used, so an unrelated parent folder is never picked up.
    """
    dirs = [user_dir] if user_dir is not None else []
    workspace = workspace.resolve()
    git_root = find_git_root(workspace)
    folder = workspace
    while True:
        dirs.append(folder / ".agents" / "skills")
        if git_root is None or folder == git_root or folder == folder.parent:
            break
        folder = folder.parent
    return dirs


def _block_scalar(indicator: str, lines: list[str]) -> str:
    """The text of a "|" (literal) or ">" (folded) YAML block."""
    text = textwrap.dedent("\n".join(lines))
    if indicator.startswith("|"):
        return text.strip()
    # Folded: lines of a paragraph join with spaces, blank lines stay breaks
    paragraphs = re.split(r"\n\s*\n", text.strip())
    return "\n".join(" ".join(p.split()) for p in paragraphs)


def _quoted_scalar(text: str) -> str:
    """The value of a single- or double-quoted YAML string."""
    quote = text[0]
    if len(text) < 2 or not text.endswith(quote):
        raise SkillError("a quoted value has no closing quote")
    inner = text[1:-1]
    if quote == "'":
        return inner.replace("''", "'")
    return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(0)), inner)


def _scalar(raw: str, more: list[str]) -> str | None:
    """
    The value of a frontmatter key, from the text after the colon and the
    indented lines below it. None for a nested map or list, which no key
    potagent reads can be.
    """
    if raw[:1] in ("|", ">"):
        return _block_scalar(raw, more)
    filled = [line.strip() for line in more if line.strip()]
    if not raw and filled and (filled[0].startswith("- ") or ":" in filled[0]):
        return None
    # Plain and quoted values can continue on indented lines, joined by spaces
    text = " ".join([raw, *filled]).strip()
    if text[:1] in ("'", '"'):
        return _quoted_scalar(text)
    return re.split(r"\s+#", text, maxsplit=1)[0]


def parse_frontmatter(text: str) -> tuple[dict[str, str | None], str]:
    """
    The frontmatter fields of a SKILL.md and the body after them.

    Covers the YAML that skills use in practice: "key: value" lines with
    plain, quoted, multi-line or block values. Nested values are skipped.
    """
    lines = text.removeprefix("\N{BYTE ORDER MARK}").splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillError("it does not start with a --- frontmatter line")
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise SkillError("its frontmatter has no closing --- line")

    fields: dict[str, str | None] = {}
    i = 1
    while i < end:
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, colon, raw = line.partition(":")
        if not colon or line[0].isspace():
            raise SkillError(f"line {i} of its frontmatter is not a 'key: value' line")
        more: list[str] = []
        while i < end and (not lines[i].strip() or lines[i][0].isspace()):
            more.append(lines[i])
            i += 1
        fields[key.strip()] = _scalar(raw.strip(), more)
    return fields, "\n".join(lines[end + 1 :]).strip()


def _name_problem(name: str) -> str | None:
    """Why a skill name breaks the specification's rules, or None."""
    if len(name) > MAX_NAME_LENGTH:
        return f"its name is longer than {MAX_NAME_LENGTH} characters"
    if not _NAME_PATTERN.fullmatch(name):
        return (
            f"its name {name!r} is not made of lowercase letters, digits "
            "and single hyphens"
        )
    return None


def load_skill(path: Path) -> tuple[Skill | None, list[str]]:
    """The skill a SKILL.md declares, or None, and warnings about it."""
    try:
        fields, _body = parse_frontmatter(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SkillError) as exc:
        return None, [f"{path}: skipped, {exc}"]

    # The specification wants the folder's name; pi and others fall back to it
    name = fields.get("name") or path.parent.name
    if problem := _name_problem(name):
        return None, [f"{path}: skipped, {problem}"]

    description = " ".join((fields.get("description") or "").split())
    if not description:
        return None, [f"{path}: skipped, it has no description"]
    warnings = []
    if len(description) > MAX_DESCRIPTION_LENGTH:
        warnings.append(
            f"{path}: its description is longer than "
            f"{MAX_DESCRIPTION_LENGTH} characters"
        )

    manual_only = (fields.get("disable-model-invocation") or "").lower() == "true"
    skill = Skill(name, description, path, model_invocable=not manual_only)
    return skill, warnings


def _find_skill_files(folder: Path, depth: int = 0) -> list[Path]:
    """
    Every SKILL.md under folder. A folder holding one is a skill, and its
    subfolders (scripts, references) are not searched.
    """
    skill_file = folder / SKILL_FILE
    if skill_file.is_file():
        return [skill_file]
    if depth >= MAX_SEARCH_DEPTH:
        return []
    try:
        children = sorted(folder.iterdir())
    except OSError:
        return []
    found: list[Path] = []
    for child in children:
        if child.name.startswith(".") or child.name in _SKIPPED_FOLDERS:
            continue
        if child.is_dir():
            found.extend(_find_skill_files(child, depth + 1))
    return found


def load_skills(dirs: Sequence[Path]) -> SkillScan:
    """
    The skills in dirs. When two share a name, the one found first wins and
    the other gets a warning. A SKILL.md reached twice (via a symlink, or a
    folder listed twice) is loaded once.
    """
    skills: dict[str, Skill] = {}
    seen: set[Path] = set()
    warnings: list[str] = []
    for folder in dirs:
        for path in _find_skill_files(folder):
            real = path.resolve()
            if real in seen:
                continue
            seen.add(real)
            skill, problems = load_skill(path)
            warnings.extend(problems)
            if skill is None:
                continue
            if (first := skills.get(skill.name)) is not None:
                warnings.append(
                    f"{path}: skipped, the name {skill.name!r} is already "
                    f"used by {first.path}"
                )
                continue
            skills[skill.name] = skill
    return SkillScan(tuple(skills.values()), tuple(warnings))


def skills_prompt_section(skills: Sequence[Skill]) -> str | None:
    """The system prompt section listing the skills the model may use."""
    listed = [skill for skill in skills if skill.model_invocable]
    if not listed:
        return None
    entries = "\n".join(f"- {s.name}: {s.description} ({s.path})" for s in listed)
    return (
        "# Skills\n"
        "Skills hold instructions for specific tasks. When a task matches a "
        "skill's description, read its SKILL.md with read_file before acting "
        "and follow it. Paths in a skill are relative to its folder.\n\n"
        f"{entries}"
    )


def is_skill_command(text: str) -> bool:
    """Whether a prompt starts with /skill:name."""
    return text.startswith(SKILL_COMMAND)


def expand_skill_command(text: str, scan: SkillScan) -> str:
    """
    The message a "/skill:name request" prompt sends: the skill's
    instructions in a <skill> block, then the request. SKILL.md is read
    again, so edits made since the scan are used.
    Other prompts are returned as they are.
    """
    if not is_skill_command(text):
        return text
    name, _, request = text[len(SKILL_COMMAND) :].partition(" ")
    name = name.strip().lower()
    request = request.strip()
    skill = scan.find(name)
    if skill is None:
        raise SkillError(
            f"Unknown skill {name!r}." if name else "Name a skill: /skill:name"
        )
    try:
        _fields, body = parse_frontmatter(skill.path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SkillError) as exc:
        raise SkillError(f"Could not read the skill {name!r}: {exc}") from exc
    location = html.escape(str(skill.path))
    block = (
        f'<skill name="{skill.name}" location="{location}">\n'
        f"Paths in this skill are relative to {skill.base_dir}.\n\n"
        f"{body}\n"
        "</skill>"
    )
    return f"{block}\n\n{request}" if request else block


def collapse_skill_block(text: str) -> str:
    """
    A sent message as the prompt that sent it: a leading <skill> block from
    expand_skill_command goes back to "/skill:name". Other text is
    returned as it is.
    """
    match = _SKILL_BLOCK.match(text)
    if match is None:
        return text
    command = f"{SKILL_COMMAND}{html.unescape(match.group(1))}"
    request = text[match.end() :]
    return f"{command} {request}" if request else command
