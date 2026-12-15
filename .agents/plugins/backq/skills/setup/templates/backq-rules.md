<!-- backq:begin (written by the backq setup; run it again to update this section) -->
## Work tracking: backq

The work of this project is planned and tracked in backq, project **{{PROJECT_NAME}}** (key `{{PROJECT_KEY}}`) in the workspace **{{WORKSPACE_NAME}}**. The IDs are in [`.agent-workflow/backq.json`](.agent-workflow/backq.json). Agents read and change tickets through the skill `backq`; its script `bq` takes the workspace from that file. At the start of a session, if the open tickets were not printed already, run the skill's `scripts/open-tickets`.

- **A ticket for every piece of work.** Before starting work the user ordered, find its ticket (by key, or with `GET /api/tickets/search`) or create one in this project: the title says the order in one line, the description says what done looks like, with a type and a priority. A small fix inside work that already has a ticket stays in that ticket.
- **The status follows the work.** `IN_PROGRESS` when the work starts; `ON_HOLD` with a comment that names what it waits for; `RESOLVED` when the checks pass and the change is merged. Only the user moves a ticket to `CLOSED`.
- **Progress goes into internal comments** (`"isInternal": true`): one comment per finished step, naming what changed, the commits or pull request, the checks run and their result, and what is left.
- **Commits and branches name the ticket.** A branch is named `<type>/{{PROJECT_KEY}}-<n>-<slug>`; a commit message ends with the line `Refs {{PROJECT_KEY}}-<n>`.
- **What is found along the way becomes a ticket.** A bug, a follow-up or an open question found during the work gets its own ticket, named by its key in a comment on the current ticket, not a TODO line in a file or a note in chat.
- **Open work lives only in backq.** The repo holds no TODO lists, task files or "open work" sections; a `HANDOFF.md` links to the tickets instead.
- **Briefs name the ticket.** In multi-agent work a brief gives the ticket key, and the session that talks to the user updates the ticket from the subagent's report.
- **Ask the user first** before deleting a ticket, moving or importing tickets in bulk, or posting a comment that the customer sees (`isInternal` not set): the skill `backq`, "Ask the user before these".
<!-- backq:end -->
