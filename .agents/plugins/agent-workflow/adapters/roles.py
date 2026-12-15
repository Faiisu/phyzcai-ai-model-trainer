"""Read the provider-neutral role files in roles/.

A role file has frontmatter with these fields, and no provider-specific ones:
  name, description
  tier:    strong | standard   (how capable a model the role needs; each adapter maps it)
  effort:  high | medium | low
  access:  read-only | read-write
  skills:  list of skill names (folders under skills/), without any plugin prefix
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Role:
    name: str
    description: str
    tier: str
    effort: str
    access: str
    skills: list[str] = field(default_factory=list)
    body: str = ""


def parse_role(path: Path) -> Role:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"{path}: no frontmatter")
    head, _, body = text[4:].partition("\n---\n")
    fields: dict[str, object] = {}
    current = None
    for line in head.splitlines():
        if not line.strip():
            continue
        if line.startswith("  - ") and current is not None:
            fields[current].append(line[4:].strip())  # type: ignore[union-attr]
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip().strip('"')
        if value == "":
            fields[key] = []
            current = key
        else:
            fields[key] = value
            current = None
    role = Role(
        name=str(fields["name"]),
        description=str(fields["description"]),
        tier=str(fields["tier"]),
        effort=str(fields["effort"]),
        access=str(fields["access"]),
        skills=[str(s) for s in fields.get("skills", [])],  # type: ignore[union-attr]
        body=body.lstrip("\n"),
    )
    if role.tier not in {"strong", "standard"}:
        raise ValueError(f"{path}: unknown tier {role.tier}")
    if role.access not in {"read-only", "read-write"}:
        raise ValueError(f"{path}: unknown access {role.access}")
    return role


def all_roles() -> list[Role]:
    return [parse_role(p) for p in sorted((ROOT / "roles").glob("*.md"))]
