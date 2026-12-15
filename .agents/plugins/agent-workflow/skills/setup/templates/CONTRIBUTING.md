# Contributing

## Layout

{{LAYOUT_TREE}}

| Part | Path | What |
|---|---|---|
{{PARTS_TABLE}}
| `repo` | the files at the root, `.github/`, `.agent-workflow/` | rules, CI, agent setup |

Boundary rules: parts talk to each other only through their contracts; models, weights, data, images and secrets never go into git.

## Where documents live

The part that owns the code owns the document (rules: the skill `writing-docs`).

| Place | What |
|---|---|
| This file | Commits, branches, CI, the checks, the layout and who owns what, decisions that span parts, and this map |
{{DOCS_TABLE}}
| Component READMEs | Build, run and test only; they link to the design docs |
| [`AGENTS.md`](AGENTS.md), the entry file of each provider, the plugin `agent-workflow` | Rules for agents ([agent setup](#agent-setup)) |
| [`CODING_STANDARDS.md`](CODING_STANDARDS.md) | Code style, formatting, and language conventions |

## Agent setup

- **Shared rules:** [`AGENTS.md`](AGENTS.md), loaded into every session and subagent through the entry file of the provider in use (for example `CLAUDE.md` with `@AGENTS.md`, or `GEMINI.md` with `@./AGENTS.md`).
- **Roles and skills:** the plugin `agent-workflow` (one role per phase of the SDLC, one skill per phase, and the skill `orchestrating` for the session that talks to the user). A role file of the same name in this repo takes precedence over the plugin's role, where the provider's adapter supports it.
- **Limit:** only the model and the tools of a role are enforced; the rest is followed, not enforced.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/) with a scope taken from the part: {{COMMIT_SCOPES}}. Several scopes are joined with a comma (`feat(backend,frontend): ...`). A breaking change has `!`.

Commit only after the tests for the change have ended and their result was read.

## Branches

Trunk-based: `{{BASE_BRANCH}}` is the working branch. Never edit or commit directly on `{{BASE_BRANCH}}` unless the user explicitly orders it. Work happens on short-lived branches (`feat/...`, `fix/...`, `docs/...`, `chore/...`) created from `{{BASE_BRANCH}}`: a normal git branch in single-agent mode, and a git worktree per branch in multi-agent mode. Who merges and pushes, and when: the skill `orchestrating`, "Merge and push".

## Never commit

Secrets (passwords, tokens, keys, webhooks, connection strings with credentials), models and weights, customer data or images, build output, dependency folders, virtual environments.

## Licences

{{LICENCE_POLICY}}

## Test environment

{{TEST_ENVIRONMENT}}

## Deployments

| What | Runbook |
|---|---|
{{DEPLOYMENTS_TABLE}}

## Live system

{{LIVE_SYSTEM}}

## Checks before saying done

{{CHECKS}}
