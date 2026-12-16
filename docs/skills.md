# Skills for AI coding sessions

Continuum ships its skills with the package: instructions an AI coding session (Claude Code, Codex, Cursor or any model) reads to write correct Continuum code. Each skill is one `SKILL.md` in Claude Code's format, which is plain Markdown.

## What is there

`continuum skills list` shows each skill and the roles it is for:

| Role | Skills |
|---|---|
| architect | quickstart, agent, workflows, temporal, handoffs, memory, recipes |
| developer | all guides, plus the setup skills for Claude Code, Codex and Cursor |
| frontend | streaming |
| tester | evaluation, testing |
| reviewer | agent, tools-mcp, testing |
| security | memory, tools-mcp |
| operations | temporal, llm-providers, observability |

The roles are in `src/continuum/skills/index.json`, so a tool can give each agent or person only the skills for their job.

## Commands

```bash
continuum skills list                      # every skill and its roles
continuum skills list --role tester        # only the tester's skills
continuum skills list --json               # the catalog, with the Continuum version
continuum skills show continuum-testing    # one skill's text
continuum skills export .claude/skills --role tester
```

`export` writes `<dest>/<name>/SKILL.md`. A file that is already there is kept; `--overwrite` replaces one that differs.

From Python:

```python
from continuum import skills

skills.names(role="tester")      # ['continuum-evaluation', 'continuum-testing']
skills.read("continuum-testing") # the SKILL.md text
skills.catalog()                 # {"continuum_version": ..., "roles": ..., "skills": [...]}
skills.export("./.claude/skills", role="tester")
```

## Versions

Skills change with Continuum releases. `catalog()` and `list --json` report the Continuum version they came from, so a tool that copies skills can tell when they changed.

## Editing a skill

The packaged copy in `src/continuum/skills/<name>/SKILL.md` is the source. `.claude/skills/` keeps the same text for this repository's own coding sessions; after editing a skill, run `continuum skills export .claude/skills --overwrite`. A test fails if the two differ.
