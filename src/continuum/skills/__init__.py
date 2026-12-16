"""Continuum's skills: instructions for AI coding sessions, shipped with the package.

Each skill is a ``SKILL.md`` (Claude Code format, plain Markdown, usable by any model).
``index.json`` records which roles each skill is for, so a tool can hand each agent only
its own skills. Skills are versioned with the package: ``catalog()`` reports the
Continuum version they came from.

    from continuum import skills
    skills.names(role="tester")            # ['continuum-evaluation', 'continuum-testing']
    skills.read("continuum-testing")       # the SKILL.md text
    skills.export("./.claude/skills", role="tester")
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib import metadata, resources
from pathlib import Path
from typing import Any

__all__ = ["Skill", "catalog", "export", "names", "read", "roles", "skills"]

SKILL_FILE = "SKILL.md"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    roles: tuple[str, ...]
    kind: str


def _root():
    return resources.files(__name__)


@lru_cache(maxsize=1)
def _index() -> dict[str, Any]:
    return json.loads((_root() / "index.json").read_text(encoding="utf-8"))


def _frontmatter(text: str) -> dict[str, str]:
    """``name`` and ``description`` from a SKILL.md's leading ``---`` block."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    out: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, sep, value = line.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def roles() -> dict[str, str]:
    """Every role a skill can be for, with a one-line meaning."""
    return dict(_index()["roles"])


def read(name: str) -> str:
    """The text of one skill's SKILL.md. ``KeyError`` for an unknown skill."""
    if name not in _index()["skills"]:
        raise KeyError(f"Unknown skill {name!r}; see continuum.skills.names()")
    return (_root() / name / SKILL_FILE).read_text(encoding="utf-8")


def skills(role: str | None = None) -> list[Skill]:
    """All skills, or only those for ``role``, in index order."""
    if role is not None and role not in _index()["roles"]:
        raise ValueError(f"Unknown role {role!r}; roles are {', '.join(roles())}")
    out = []
    for name, entry in _index()["skills"].items():
        if role is not None and role not in entry["roles"]:
            continue
        meta = _frontmatter(read(name))
        out.append(Skill(name, meta.get("description", ""), tuple(entry["roles"]), entry["kind"]))
    return out


def names(role: str | None = None) -> list[str]:
    return [s.name for s in skills(role)]


def catalog(role: str | None = None) -> dict[str, Any]:
    """The skills as plain data, with the Continuum version they belong to."""
    try:
        version = metadata.version("shyftlabs-continuum")
    except metadata.PackageNotFoundError:
        version = "unknown"
    return {
        "continuum_version": version,
        "roles": roles(),
        "skills": [{**asdict(s), "roles": list(s.roles)} for s in skills(role)],
    }


def export(
    dest: str | Path,
    *,
    role: str | None = None,
    only: list[str] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Copy skills to ``dest/<name>/SKILL.md`` (the layout Claude Code reads).

    A file that is already there is left alone unless ``overwrite`` (and it differs);
    returns the files written.
    """
    chosen = names(role)
    if only:
        unknown = [n for n in only if n not in _index()["skills"]]
        if unknown:
            raise KeyError(f"Unknown skill(s): {', '.join(unknown)}")
        chosen = [n for n in chosen if n in only]
    written = []
    for name in chosen:
        target = Path(dest) / name / SKILL_FILE
        text = read(name)
        if target.exists():
            current = target.read_text(encoding="utf-8")
            if current == text or not overwrite:
                continue  # already there, or someone's own edits we must not replace
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written
