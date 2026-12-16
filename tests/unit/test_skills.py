"""continuum.skills: the packaged skills catalog and the `continuum skills` commands."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from continuum import skills
from continuum.cli import main

PACKAGE_SKILLS = Path(skills.__file__).parent
REPO = Path(__file__).resolve().parents[2]


def _packaged_dirs() -> set[str]:
    return {
        p.name for p in PACKAGE_SKILLS.iterdir() if p.is_dir() and p.name.startswith("continuum-")
    }


# ------------------------------------------------------------------ catalog


def test_index_lists_exactly_the_packaged_skills():
    assert set(skills.names()) == _packaged_dirs()


def test_each_skill_names_itself_and_says_what_it_is_for():
    for s in skills.skills():
        text = skills.read(s.name)
        assert text.startswith("---\n")
        assert skills._frontmatter(text)["name"] == s.name
        assert len(s.description) > 20


def test_every_role_is_known_and_every_known_role_has_a_skill():
    known = set(skills.roles())
    used = {r for s in skills.skills() for r in s.roles}
    assert used <= known
    assert known <= used


def test_role_filter():
    assert skills.names(role="tester") == ["continuum-evaluation", "continuum-testing"]
    assert "continuum-testing" not in skills.names(role="architect")


def test_unknown_role_and_unknown_skill_are_errors():
    with pytest.raises(ValueError, match="Unknown role"):
        skills.names(role="nobody")
    with pytest.raises(KeyError):
        skills.read("continuum-nope")


def test_catalog_carries_the_continuum_version():
    data = skills.catalog()
    assert data["continuum_version"]
    assert {s["name"] for s in data["skills"]} == _packaged_dirs()
    assert all(isinstance(s["roles"], list) for s in data["skills"])


# ------------------------------------------------------------------ export


def test_export_writes_the_claude_code_layout(tmp_path):
    written = skills.export(tmp_path, role="tester")
    assert sorted(p.parent.name for p in written) == ["continuum-evaluation", "continuum-testing"]
    assert (tmp_path / "continuum-testing" / "SKILL.md").read_text() == skills.read(
        "continuum-testing"
    )


def test_export_keeps_edited_files_unless_overwrite(tmp_path):
    skills.export(tmp_path, only=["continuum-testing"])
    target = tmp_path / "continuum-testing" / "SKILL.md"
    target.write_text("my own notes")
    assert skills.export(tmp_path, only=["continuum-testing"]) == []
    assert target.read_text() == "my own notes"
    assert skills.export(tmp_path, only=["continuum-testing"], overwrite=True) == [target]
    assert target.read_text() == skills.read("continuum-testing")


def test_export_skips_files_already_up_to_date(tmp_path):
    skills.export(tmp_path, only=["continuum-agent"])
    assert skills.export(tmp_path, only=["continuum-agent"]) == []


def test_export_rejects_unknown_names(tmp_path):
    with pytest.raises(KeyError):
        skills.export(tmp_path, only=["continuum-nope"])
    assert not any(tmp_path.iterdir())


# ------------------------------------------------------------------ repo and packaging


@pytest.mark.skipif(
    not (REPO / ".claude" / "skills").is_dir(), reason="needs the repository checkout"
)
def test_repo_claude_skills_are_the_packaged_files():
    """Continuum's own coding sessions read .claude/skills; it must be the same text.
    To re-sync after editing a packaged skill: continuum skills export .claude/skills --overwrite"""
    for name in _packaged_dirs():
        repo_file = REPO / ".claude" / "skills" / name / "SKILL.md"
        assert repo_file.read_text() == skills.read(name), name


def test_pyproject_ships_the_skills():
    data = tomllib.loads((REPO / "pyproject.toml").read_text())
    patterns = data["tool"]["setuptools"]["package-data"]["continuum.skills"]
    assert "index.json" in patterns and "continuum-*/SKILL.md" in patterns


# ------------------------------------------------------------------ CLI


def test_cli_list_json(capsys):
    assert main(["skills", "list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["skills"]) == len(_packaged_dirs())


def test_cli_list_for_a_role(capsys):
    assert main(["skills", "list", "--role", "frontend"]) == 0
    assert "continuum-streaming" in capsys.readouterr().out


def test_cli_errors_exit_2(capsys):
    assert main(["skills", "list", "--role", "nobody"]) == 2
    assert main(["skills", "show", "continuum-nope"]) == 2
    assert "Unknown skill" in capsys.readouterr().err


def test_cli_show_and_export(tmp_path, capsys):
    assert main(["skills", "show", "continuum-quickstart"]) == 0
    assert capsys.readouterr().out == skills.read("continuum-quickstart")
    assert main(["skills", "export", str(tmp_path), "--name", "continuum-quickstart"]) == 0
    assert (tmp_path / "continuum-quickstart" / "SKILL.md").exists()


# ------------------------------------------------------------------ examples


def _continuum_imports(text: str) -> list[tuple[str, str]]:
    """(module, name) for every `from continuum... import ...` in the skill's Python blocks."""
    import ast
    import re

    found = []
    for block in re.findall(r"```python\n(.*?)```", text, flags=re.S):
        lines = block.splitlines()
        for i, line in enumerate(lines):
            if not line.startswith("from continuum"):
                continue
            stmt = line
            k = i
            while stmt.count("(") > stmt.count(")") and k + 1 < len(lines):
                k += 1
                stmt += "\n" + lines[k]
            node = ast.parse(stmt).body[0]
            found += [(node.module, alias.name) for alias in node.names]
    return found


def test_every_continuum_import_in_the_skills_exists():
    """A skill's example must not send a coding agent to a name Continuum does not have."""
    import importlib
    import importlib.util

    has_temporal = importlib.util.find_spec("temporalio") is not None
    missing = []
    for name in skills.names():
        for module, attr in _continuum_imports(skills.read(name)):
            if module.startswith("continuum.temporal") and not has_temporal:
                continue  # needs the [temporal] extra; the Temporal skill says so
            try:
                mod = importlib.import_module(module)
            except ImportError as exc:
                missing.append(f"{name}: {module} ({exc})")
                continue
            if not hasattr(mod, attr):
                missing.append(f"{name}: {module}.{attr}")
    assert not missing, missing


def test_the_import_check_finds_names():
    assert ("continuum.llm.utils", "supports_tools_with_json_mode") in _continuum_imports(
        skills.read("continuum-llm-providers")
    )
