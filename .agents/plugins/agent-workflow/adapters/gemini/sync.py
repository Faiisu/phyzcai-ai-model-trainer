#!/usr/bin/env python3
"""Copy agent-workflow's skills and roles into a project for Gemini CLI.

Usage: python3 sync.py <project_dir> [--plugin <name>]

With --plugin, only the skills of plugins/<name>/ are copied; its `setup` skill is
copied as `<name>-setup`.

Writes, inside the project:
  .gemini/skills/<name>/...   every skill of the plugin except `setup`, copied as is
  .gemini/agents/<role>.md    every role, in Gemini CLI form (see adapters/roles.py)

The files are derived from the repo, so an existing copy is replaced. Files the setup
writes by filling placeholders (AGENTS.md, GEMINI.md, ...) are not touched here.
Gemini CLI takes no model or effort setting in a role file, so the tier and effort of a
role are not written; the access of a role becomes its tool list.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # adapters/
from roles import ROOT, all_roles  # noqa: E402

READ_ONLY_TOOLS = ["read_file", "grep_search", "glob", "list_directory"]
SKIP_SKILLS = {"setup"}


def render(role) -> str:
    lines = [
        "---",
        f"name: {role.name}",
        f'description: "{role.description}"',
        "kind: local",
    ]
    if role.access == "read-only":
        lines.append("tools:")
        lines += [f"  - {tool}" for tool in READ_ONLY_TOOLS]
    lines.append("---")
    lines.append("")
    if role.skills:
        lines.append("Skills to read before the work, in this project (each is a folder under `.gemini/skills/`):")
        lines += [f"- `.gemini/skills/{s}/SKILL.md`" for s in role.skills]
        lines.append("")
    lines.append(role.body)
    return "\n".join(lines)


def copy_plugin(project: Path, name: str) -> int:
    source = ROOT / "plugins" / name / "skills"
    if not source.is_dir():
        print(f"unknown plugin: {name}", file=sys.stderr)
        return 2
    copied = []
    for skill in sorted(p for p in source.iterdir() if p.is_dir()):
        target_name = f"{name}-setup" if skill.name == "setup" else skill.name
        target = project / ".gemini" / "skills" / target_name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(skill, target)
        if target_name != skill.name:
            manifest = target / "SKILL.md"
            text = manifest.read_text(encoding="utf-8")
            manifest.write_text(text.replace("name: setup\n", f"name: {target_name}\n", 1), encoding="utf-8")
        copied.append(target_name)
    print(f"skills copied to .gemini/skills: {', '.join(copied)}")
    return 0


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[2] == "--plugin":
        return copy_plugin(Path(sys.argv[1]).resolve(), sys.argv[3])
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    project = Path(sys.argv[1]).resolve()

    skills_dst = project / ".gemini" / "skills"
    copied = []
    for skill in sorted(p for p in (ROOT / "skills").iterdir() if p.is_dir()):
        if skill.name in SKIP_SKILLS:
            continue
        target = skills_dst / skill.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(skill, target)
        copied.append(skill.name)

    agents_dst = project / ".gemini" / "agents"
    agents_dst.mkdir(parents=True, exist_ok=True)
    written = []
    for role in all_roles():
        (agents_dst / f"{role.name}.md").write_text(render(role), encoding="utf-8")
        written.append(role.name)

    print(f"skills copied to {skills_dst.relative_to(project)}: {', '.join(copied)}")
    print(f"roles written to {agents_dst.relative_to(project)}: {', '.join(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
