---
name: setup
description: "Make backq the place where this repo's work is planned and tracked: check the backq token, link the repo to a backq workspace and project (creating the project if asked), write .agent-workflow/backq.json and the tracking rules into AGENTS.md, and optionally move open TODO lists into backq tickets."
disable-model-invocation: true
---

# Set up a project to be managed in backq

After this skill, the repo in the working directory is linked to one backq project, every session starts with that project's open tickets (`open-tickets`, run by a hook where the provider's adapter has one, else by the agent as the rules say), and the project's rules tell agents to track all work there. It can be run again: it updates the link and the rules section in place.

`bq` and `open-tickets` below are the scripts in `../backq/scripts/`, relative to this skill's folder. Read the skill [`backq`](../backq/SKILL.md) first: its rules on workspaces, IDs, response shapes and errors apply to every call here.

## Steps

1. **Read the repo.** The project name (README, package files, the folder name), the git remote, whether `AGENTS.md`, the provider's entry file (for example `CLAUDE.md` or `GEMINI.md`) and `.agent-workflow/backq.json` exist, and where open work is written down now: `TODO.md`, `TODO` or `FIXME` lists in docs, an "open work" section in a `HANDOFF.md`, task files. If `.agent-workflow/backq.json` exists, this is a re-run: keep its values as the defaults below.

2. **Check the token:** `bq GET /api/me`.
   - No token or 401: ask the user to create a token on their profile page in backq and to add the line `BACKQ_TOKEN=bq_…` to `~/.config/backq/env`, then `chmod 600 ~/.config/backq/env` (in Pane: `secrets_request`). **Never ask for the token in chat and never print it.** For a local backq, the same file takes `BACKQ_URL=http://localhost:3000`. Repeat the check when the user says it is done.
   - Another failure: report the HTTP code and the `error` text exactly and stop.
   - Keep `data.user.id` and the user's name for step 8.

3. **Choose the workspace:** `bq GET /api/workspaces`. With one workspace, take it. With several, ask the user which one (names, not IDs), recommending the one in `.agent-workflow/backq.json` on a re-run.

4. **Choose or create the backq project:** `bq -w <workspaceId> GET /api/projects`.
   - Recommend a project whose name or key matches the repo. Ask the user in one question: link that project, link another one from the list, or create a new one.
   - To create: propose a name (the repo's project name) and a key (2–10 uppercase letters, for example `API`), let the user change them, then `bq -w <workspaceId> POST /api/projects '{"name":"…","key":"…","description":"…"}'`. Creating needs the ADMIN role in the workspace: on a failure, report the code and the `error` text and offer to link an existing project instead.

5. **Write `.agent-workflow/backq.json`** (no secrets; it is meant to be committed):

   ```json
   {
     "url": "https://backq.io",
     "workspaceId": "<id>",
     "workspaceName": "<name>",
     "projectId": "<id>",
     "projectKey": "<KEY>",
     "projectName": "<name>"
   }
   ```

   `url` is the `BACKQ_URL` the token was checked against. Check it with `jq . .agent-workflow/backq.json` and `bq GET /api/projects/<projectId>`.

6. **Write the rules.** Fill [`templates/backq-rules.md`](templates/backq-rules.md) (`{{PROJECT_NAME}}`, `{{PROJECT_KEY}}`, `{{WORKSPACE_NAME}}`) and put it into `AGENTS.md` if that file exists, otherwise into the provider's entry file (created with a `# <project name>` heading if missing).
   - If the file already has a `<!-- backq:begin` … `<!-- backq:end -->` block, replace that block and nothing else.
   - Otherwise append the block at the end of the file.
   - Then look in the project's other rule files (the entry files, `AGENTS.md`, `CONTRIBUTING.md`, a `HANDOFF.md` template) for text that contradicts the block: open work kept in files, another tracker named as the place for tasks, a branch or commit naming rule. Do not change that text yourself: show each passage to the user and change it only as they decide.
   - Show the user the diff of every rule file you changed.

7. **Move the open work** (only if step 1 found any). Show the items as a list of proposed tickets (title, type, priority) and ask whether to create them. On a yes, create each with `bq -w <workspaceId> POST /api/tickets`, print each new key as it is created, and replace the list in the file with one line that links to the backq project. On a no, leave the files as they are and say that the rules now ask for open work to live in backq.

8. **Share with the team**, after asking:
   - Claude Code: if `.claude/settings.json` does not already enable `backq@faiisu-workflow`, run `claude plugin marketplace add Faiisu/myAgents --scope project` and `claude plugin install backq@faiisu-workflow --scope project`.
   - Gemini CLI: the copies in `.gemini/skills/backq/` and `.gemini/skills/backq-setup/` are committed with the repo.
   Each person still needs their own token in `~/.config/backq/env`.

9. **Check**, and repeat the step that failed until all of these hold:
   - `jq -e '.workspaceId and .projectId and .projectKey' .agent-workflow/backq.json` passes;
   - `bq GET /api/projects/<projectId>` returns the project;
   - exactly one `<!-- backq:begin` and one `<!-- backq:end -->` are in the rule file, and `grep -n '{{' <rule file>` prints nothing inside the block;
   - `bash <this skill's folder>/../backq/scripts/open-tickets "$PWD"` prints the project and its open tickets (or "No open … tickets"), not an error.

10. **Report** in the user's language: the workspace and project linked (created or existing), each file as written, updated or left as it was, the tickets created in step 7 by key, and that the next session will start with the open tickets. Name the files to commit (`.agent-workflow/backq.json`, the rule file, `.claude/settings.json` or `.gemini/skills/` if changed); commit them only if the user asks or the project's rules say to commit after each unit of work.
