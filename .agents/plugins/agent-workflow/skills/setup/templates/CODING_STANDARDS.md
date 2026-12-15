# Coding Standards

Single source of truth for code style, formatting, and language-level conventions across the repository.

## Scope

{{STANDARDS_SCOPE}}

## General rules

These rules apply in every language; repo-wide governance lives in the linked owners:

- **English only:** Code, identifiers, comments, logs, error messages, commits, and docs are written in English ([`AGENTS.md`](AGENTS.md#english-for-all-code-and-documents)).
- **Layer and contract boundaries:** Parts talk to each other only through their contracts ([`CONTRIBUTING.md`](CONTRIBUTING.md#layout)); backend logic stays out of frontends (skill `backend-owns-logic`).
- **Explicit errors:** Handle or wrap errors explicitly; never swallow exceptions or return values silently.
- **Lean and clear:** Prefer small, single-purpose functions with shallow nesting, explicit names, and no dead code or unused imports.
- **Comments say what is:** Comments describe the present code, not its history ([`AGENTS.md`](AGENTS.md#documents)).
- **Tests and secrets:** Never commit secrets, model weights, or generated artifacts ([`CONTRIBUTING.md`](CONTRIBUTING.md#never-commit)), and never loosen existing tests to make code pass ([`AGENTS.md`](AGENTS.md#do-not-change-tests-without-asking-the-user)).

{{LANGUAGE_SECTIONS}}

## Shell

- Use `#!/usr/bin/env bash` and `set -euo pipefail`. Quote variable expansions (`"$var"`).

## Running the checks

{{LINT_COMMANDS}}
