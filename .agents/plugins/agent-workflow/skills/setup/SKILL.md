---
name: setup
description: "Write the project-side rule files of agent-workflow (AGENTS.md, CODING_STANDARDS.md, CONTRIBUTING.md, .agent-workflow/required-reading.txt, and the entry file of the provider in use) into the current repo, filled in for this project."
disable-model-invocation: true
---

# Set up a project for agent-workflow

The roles and skills of the plugin read rules that live in the project: `AGENTS.md`, `CODING_STANDARDS.md` and `CONTRIBUTING.md`, and the list of required reading in `.agent-workflow/required-reading.txt`. This skill writes them from the templates in `skills/setup/templates/` of the plugin root (the folder that holds `skills/`), filled in for the repo in the working directory. The entry file of the provider in use (for example `CLAUDE.md` for Claude Code, `GEMINI.md` for Gemini CLI) comes from that provider's adapter in `adapters/<provider>/`, and it loads `AGENTS.md`.

## Steps

1. **Read the repo first.** Find what the files can state without asking: the README, build and package files, CI workflows, lint configs, test commands, the folder layout, existing docs and their folders, the default branch (`git symbolic-ref --short refs/remotes/origin/HEAD`, else the current branch).
2. **Ask the user only for decisions**, in one round, each question with a recommended answer: the placeholders below that the repo cannot answer. Never ask for a secret; ask only where secrets are kept.
3. **Write each file** to its target path. A target that exists already is never overwritten: show the user what the template would add, and merge only the parts the user accepts.
4. **Fill every placeholder** `{{NAME}}` with the project's value. Lists and tables are written in the form the template shows around the placeholder. A section that does not apply to the project is deleted with its heading.
5. **Check**, and repeat steps 3 to 4 until both hold:
   - `grep -rn '{{' AGENTS.md CODING_STANDARDS.md CONTRIBUTING.md .agent-workflow/required-reading.txt` and the entry file of the provider print nothing;
   - every relative link in the written files points to a file or heading that exists, and every path in `.agent-workflow/required-reading.txt` exists.
6. **Report** each file as written, merged or left as it was, and list the upstream skills of the [README](README.md#upstream-skills) that the user may want to install.

## Templates and placeholders

| Template | Target |
|---|---|
| `AGENTS.md` | `AGENTS.md` |
| `CODING_STANDARDS.md` | `CODING_STANDARDS.md` |
| `CONTRIBUTING.md` | `CONTRIBUTING.md` |
| `required-reading.txt` | `.agent-workflow/required-reading.txt` |

| Placeholder | Value | Found in |
|---|---|---|
| `{{PROJECT_NAME}}` | Name of the project | README, package files |
| `{{BASE_BRANCH}}` | The working branch | git |
| `{{MACHINE}}` | Where the system is developed and run (a machine, "developers' machines", a cloud account) | ask |
| `{{USER_LANGUAGE}}` | The language the user writes in | the user's messages |
| `{{SECRETS_LOCATION}}` | Where secrets live outside the repo (a path outside the repo, a secret manager), never the secrets | ask |
| `{{PARTS}}` | The part names, as an inline list in backticks (for example `` `backend`, `frontend`, `docs`, `repo` ``) | folder layout |
| `{{PARTS_TABLE}}` | One table row per part: name, path, what it is | folder layout |
| `{{LAYOUT_TREE}}` | A short tree of the top folders, in a code block | folder layout |
| `{{DOCS_TABLE}}` | One table row per place of documents: ADRs and their index, architecture, runbooks, `HANDOFF.md` (status and open work), contracts | existing docs; ask where none exist |
| `{{COMMIT_SCOPES}}` | The commit scopes, one per part | parts |
| `{{LICENCE_POLICY}}` | Which licences of dependencies, models and data the project accepts (for example "Apache-2.0, MIT, BSD; no AGPL and nothing that needs a paid licence for commercial use") | ask |
| `{{TEST_ENVIRONMENT}}` | Where the system is tried in real use without touching the live system, and its runbook | ask |
| `{{DEPLOYMENTS_TABLE}}` | One table row per deployable part and its runbook | deploy scripts, runbooks; ask |
| `{{LIVE_SYSTEM}}` | The read-only command that shows what runs, and what agents may never do to the live system | ask |
| `{{CHECKS}}` | One bullet or table row per part: the commands that must pass before a change is done, and the documentation check | CI, package scripts, Makefile |
| `{{STANDARDS_SCOPE}}` | Which configs (`.editorconfig`, linters) enforce the standards, and where | lint configs |
| `{{LANGUAGE_SECTIONS}}` | One `## <Language>` section per language in the repo: lint and format config, logging, test framework, packaging | lint configs, package files |
| `{{LINT_COMMANDS}}` | The commands that run the checks, in a code block | CI, package scripts |
| `{{REQUIRED_READING}}` | The files the orchestrator reads at session start, one per line (for example `docs/handoff/HANDOFF.md` and a runbook of the development machine) | existing docs |
