# AGENTS.md — rules for every agent working in this repo

These rules apply to every agent, in every role. Also read [`CODING_STANDARDS.md`](CODING_STANDARDS.md) (code style, formatting, and language conventions) before writing code. The roles are the subagents of the plugin `agent-workflow`, and how each step of the work is done lives in its skills ([agent setup](CONTRIBUTING.md#agent-setup)). If a role or a skill differs from this file, this file counts.

---

## Start of a round

- **Work on a new branch, never directly on `{{BASE_BRANCH}}`.** Before editing any file, create a short-lived branch (`feat/...`, `fix/...`, `docs/...`, `chore/...`) from the latest `{{BASE_BRANCH}}`: a normal git branch in single-agent mode, or a git worktree per branch in multi-agent mode. Never edit or commit directly on `{{BASE_BRANCH}}` unless the user explicitly orders it.
- **At the start of every round of work** an agent merges the latest base branch (`{{BASE_BRANCH}}`) into its own branch. A new message that gives an agent more work starts a new round. Reviewer and tester do not merge, because that would change the code under check: they read a rule file of the base branch with `git show {{BASE_BRANCH}}:<file>`.
- **When a rule changes during the work**, the orchestrator commits the rule and starts a new agent for the rest of the work instead of giving the running one more work: a running agent keeps the rules it started with. An agent reads a changed rule from the file, never from a summary of it.
- An agent says in its report the commit of `{{BASE_BRANCH}}` that it started from.
- An agent invokes every skill that its brief names before it starts the work.

## English for all code and documents

Write everything that goes into the repo in English: code, identifiers, comments, log and error messages, commit messages, docs (ADRs, runbooks, architecture, plans, READMEs, HANDOFF), schemas and examples. A document in another language is translated when it is next edited. User-visible product text follows the product's language settings. Chat replies to the user follow the language the user writes in.

## Documents

Before editing any document, and after any change of the system (code, contract, settings, deployment, removal), follow the skill `writing-docs`. Documents, comments and tests describe only the present; git keeps the past.

## A rule stays word for word

A rule the user approved is never reworded to fit the code. When the code does not follow it, the rule stays word for word and the places that break it are named, or the code is fixed.

## Do what was ordered

- Do what the user ordered, plus a short health check after a change to a live system. Timed live trials, before/after comparison periods and automatic keep-or-revert steps run only when the user asks for them.
- Technical function first: propose no decoration or optional extras. When a limit is found in an extra, propose removing it before extending it. List existing things to the user before cutting them.

## Secrets, git and where data comes from

- Never write passwords, keys, webhooks or tokens into files or commits, and never show them in chat. Secrets live outside the repo: {{SECRETS_LOCATION}}.
- Never put model weights, datasets or other large binaries into git.
- Check the licence of every new dependency, model or dataset against [the policy](CONTRIBUTING.md#licences) before proposing it.
- Merge and push: the skill `orchestrating`, "Merge and push".
- Before saying that data is real or mock, trace where it comes from in the code; do not guess.
- Checks to run before saying a change is done: [`CONTRIBUTING.md`](CONTRIBUTING.md#checks-before-saying-done); for frontend changes also the skill `frontend-design-check`.

## Do not change tests without asking the user

Never change an existing test to fit the code. Changing means editing, loosening, skipping, renaming or deleting a test, its expected values, fixtures or golden files, and scripts that check the system (for example conformance checks). When a test fails, fix the system.

If a test itself seems wrong or a decision made it outdated, leave it as it is, even failing, and ask the user first. Say which test, what it expects, what the system does now, why they differ, and the change you propose. Change it only after the user agrees to that test.

Exception: when an ordered change alters the structure or adds a feature, a test that this change makes outdated may be changed without asking; the report names each such test, what changed in it and why. This exception never applies to work that re-implements or improves an existing part that must keep working as before: there a failing test means the system is fixed, and the rule above holds.

New tests may be added. A subagent does not ask the user itself; it reports the proposal to the orchestrator, and the orchestrator's own opinion is not an approval.

## Reports to the user

A report says where every part of it comes from. This holds for status reports, results, findings, questions and lists of decisions.

- **Topic:** the user's order or the work that raised the part, for example "login page, ordered by the user" or "CI failure after the push". Group the report by topic, or add a topic column, and give each topic its status: done, in progress, not started, or waiting for the user.
- **Part:** the place in the repo that the work touches, named as in [the layout](CONTRIBUTING.md#layout) ({{PARTS}}). Work that touches several parts names all of them. Work on a machine that changes no code says so.
- **Background before a decision:** before asking the user to decide about a file, script or test, say what it is, who or which work made it, and what it is used for.
- **Item numbers** stay the same from one message to the next until the item is closed.

A subagent gives the topic and the parts in its report to the orchestrator in the same form.

## Background commands end

A command that waits for ever makes a finished agent look busy, and nobody sees that its work is over.

- **Every wait has a time limit** (for example `timeout 600 …`, or a loop with an end time). When the limit is reached, look at what is there and report it; do not just wait again.
- **Wait for a condition, not for a fixed time:** a loop that checks it about every second (process up, port open or free, unit active, file present), then goes on at once. A fixed wait is kept only where a runbook names it.
- **Wait for a process by its number** (`wait "$pid"`, or a loop on `kill -0 "$pid"`), not by searching for its name: `pgrep -f` also finds the shell that does the waiting. A command in the background gets no input, so it must not read from it (`</dev/null`).
- **Stop a process by its unit name or its process number**, never with `pkill` or `killall`: they also hit processes of the live system and of other agents.
- **Before its report, an agent stops every background command and process that it started**, a headless browser and a test server too, checks that they are gone, and says in the report that nothing is left, or what is left and why. It stops only its own, and never a process of the live system.
- The orchestrator checks for background commands that are still running before it tells the user that an agent works, or that none does.
