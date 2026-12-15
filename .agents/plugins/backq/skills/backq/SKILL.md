---
name: backq
description: "Work with the backq ticket-support system (backq.io) through its REST API: find, create, update, comment on, archive and attach files to tickets; list workspaces, projects, sprints and teams; log time and timers; expenses; notifications; dashboard metrics; the customer portal; and the Orchestra task ledger. Use whenever the user mentions backq, BackQ, a bq_ or oql_ token, a ticket key like API-42 on backq, or asks to read or change tickets, timesheets or the Orchestra ledger there."
---

# backq API

backq is a ticket-support system. Every call goes through `scripts/bq`, a curl wrapper that adds the token, the workspace header and the Orchestra version header, URL-encodes `-q` values, prints the body, prints `HTTP <code>` on stderr, and exits 1 on 4xx/5xx.

```bash
B=<skill-dir>/scripts/bq   # <skill-dir>: the base directory shown when this skill loads
$B GET /api/me                                   # who the token belongs to
$B -w "$WS" -q status=OPEN -q priority=HIGH GET /api/tickets
$B PATCH /api/tickets/$ID '{"status":"IN_PROGRESS"}'
$B -F file=@screenshot.png POST /api/tickets/$ID/attachments
$B -w "$WS" POST /api/tickets/export '{"ticketIds":["id1","id2"]}' | jq -r .data.csv > tickets.csv
```

`bq -h` lists every option.

## Setup

- `BACKQ_TOKEN`: a `bq_…` token that the user makes on their profile page in backq, or a ledger client token (`oql_…`) for Orchestra calls. Put it in `~/.config/backq/env` (chmod 600), which `bq` sources itself, so the token never appears in a command line or in chat. If no token is set, ask the user to create one and put it there (`secrets_request` in Pane). Never ask them to paste it into chat.
- `BACKQ_URL`: `https://backq.io` by default. Local dev is `http://localhost:3000`.
- `BACKQ_WORKSPACE`: optional default for `X-Workspace-Id`.
- **A linked project.** A repo set up with the backq setup has `.agent-workflow/backq.json` (`url`, `workspaceId`, `projectId`, `projectKey`); `bq` takes the workspace and URL from it, so `-w` can be left out there. Use its `projectId` for new tickets and ticket lists, and follow the section "Work tracking: backq" in the project's rules. A repo without the file is not linked: the setup links it.
- Check the token first with `GET /api/me`. `GET /api/health` needs no auth.

## Rules that are easy to get wrong

1. **Workspace context.** The list and create endpoints for tickets, projects, timesheet entries, notifications and the dashboard summary need the `X-Workspace-Id` header (`-w`). Get the IDs from `GET /api/workspaces` (`data[].id`). If the user has several workspaces and hasn't named one, ask which. Endpoints that take a ticket or project `{id}` work without the header.
2. **IDs vs. keys.** `{id}` in a path is the internal ID (e.g. `cltck001`), not the key (`API-42`). To go from a key to an ID, use `GET /api/tickets/search -q q=API-42` and take `tickets[].id`.
3. **Response envelopes differ between endpoints.** Lists of tickets are `{success, tickets}`, a single ticket is `{success, ticket}`, `PATCH /api/tickets/{id}` returns `{success, data:{ticket,…}}`, and most others return `{success, data}`. Check the endpoint's line under Responses in its reference file. Don't assume one shape for everything.
4. **Errors.** Most failures come back as **400** `{error}` (not 404/403), and 401 means a bad or missing token. When a call fails, report the code and the `error` text exactly; don't guess at the cause.
5. **The spec's types can be wrong.** Some arrays and booleans are typed `string` in the spec (`assigneeIds`, `ticketIds`, `ops`, `archived`, `isInternal`). Follow the description: send real JSON arrays and booleans.
6. **Enums.** Ticket status values are `OPEN|IN_PROGRESS|RESOLVED|CLOSED|ON_HOLD`, priority values are `LOW|MEDIUM|HIGH|CRITICAL`, and type values are `BUG|TASK|FEATURE_REQUEST|QUESTION|EPIC`. Projects can also have custom keys (`projectStatusKey` and the others; see `PATCH /api/tickets/{id}`). Custom sub-statuses come from `GET /api/workspaces/{id}/sub-statuses`.
7. **Comments page by time.** `GET /api/tickets/{id}` includes only the newest 20 comments. For older ones, use `GET /api/tickets/{id}/comments` with `before=` to page back or `since=` to page forward. `hasMore` says whether another page exists.
8. **Multi-assignee.** `assigneeIds` (an array whose first entry is the lead) takes precedence over `assigneeId`. An empty array clears all assignees.

## Ask the user before these

Get a clear yes in chat that names the ticket or object first. The request itself counts as the yes if it already named them.

- `DELETE /api/tickets/{id}`, `POST /api/tickets/bulk-delete`, `DELETE /api/projects/{id}`, `DELETE /api/teams/{id}`. These are **permanent**. Offer `POST /api/tickets/{id}/archive {"archived":true}` first, which can be reversed with `{"archived":false}` or `DELETE …/archive`.
- `POST /api/tickets/bulk-move` (needs `"confirmMove": true`) and `POST /api/tickets/bulk-import/commit`. Run `…/bulk-import/preview` and show the result before you commit.
- Comments that customers can see. Unless you send `"isInternal": true`, the reporter sees the comment, so show the user the text before you post it.
- `POST /api/workspaces/{id}/transfer-ownership`, `POST /api/workspaces/{id}/leave`, `DELETE /api/user/tokens/{id}`, `PUT /api/user/password`, and the Orchestra admin calls (mint, change or revoke a client).

Reads, creating tickets the user asked for, and status, field or assignee changes they asked for can go ahead without asking.

## Ticket rules

Before you create, change or comment on a ticket, read [references/ticket-rules.md](references/ticket-rules.md). It covers how to pick the project and ticket, the required fields, which status, priority and assignee values to use, when a comment is internal, and the read-back check after each write.

## Common tasks

| Task | Calls |
|---|---|
| My open tickets | `GET /api/me` → `data.user.id`; `GET /api/tickets -w WS -q assigneeId=<id> -q status=OPEN` |
| Read a ticket by its key | `GET /api/tickets/search -q q=API-42` → `GET /api/tickets/{id}` |
| Create a ticket | `GET /api/projects -w WS` → `POST /api/tickets -w WS {projectId,title,description,priority?,type?}` |
| Move a ticket and leave a note | `PATCH /api/tickets/{id} {"status":"RESOLVED"}` then `POST /api/tickets/{id}/comments {"content":"…","isInternal":true}` |
| Fetch an attachment | `GET /api/tickets/{id}/attachments` → `bq -o file GET /api/attachments/{attId}/download` |
| Track time | `POST /api/timesheet/timer {"action":"start","ticketId":…}` … `{"action":"stop"}`, or `POST /api/timesheet/entries -w WS` |
| Overview | `GET /api/dashboard/summary -w WS`, `/trends`, `/performance`, `/sla` |

## Orchestra Ledger (`/api/orchestra/v1/…`)

This is a separate subsystem with its own rules. Read [references/orchestra-ledger.md](references/orchestra-ledger.md) before using it.

- Ledger calls (`state`, `changes`, `sync`, `rows`, `snapshot`, `events`, `impact`) use an **`oql_` client token** that is bound to one project. A `bq_` token doesn't work for them. The admin calls (create a project, set settings, manage clients) use the `bq_` token of a workspace owner or admin. Use `BACKQ_TOKEN=oql_… bq …` for a single call.
- `bq` sends `X-Orchestra-Version` from `BACKQ_ORCHESTRA_VERSION` (default `1.0.0`). A 426 `client_too_old` means the version is below the project's floor, which `GET …/state` reports as `minWriterVersion`.
- Every response is `{success:true,data}` or `{success:false,error:<code>,message,details?}`.
- `sync` writes 1–500 ops in one transaction (atomic by default). Each op needs its own `opId`, a v4 or v7 UUID (`uuidgen | tr A-Z a-z`). `row.put` compares against `baseRev` (use `null` to create a row). Reuse the same `opId` when you retry the same op.
- Pages: for `changes`, `events` and `history`, repeat with `since=nextSince` while `more` is true. For `rows`, repeat with `cursor=nextCursor`.
- Health: `GET /api/health/orchestra`.

## Reference

Each file lists the endpoints for one tag, with their parameters, body fields and response shapes. Open only the one you need. To check a detail the summary leaves out (examples, nested fields), grep `references/openapi.yaml`.

| Area | File | Endpoints |
|---|---|---|
| Authentication | [references/authentication.md](references/authentication.md) | 2 |
| User Profile | [references/user-profile.md](references/user-profile.md) | 5 |
| API Tokens | [references/api-tokens.md](references/api-tokens.md) | 4 |
| Workspaces | [references/workspaces.md](references/workspaces.md) | 14 |
| Projects | [references/projects.md](references/projects.md) | 9 |
| Tickets | [references/tickets.md](references/tickets.md) | 34 |
| Files | [references/files.md](references/files.md) | 1 |
| Comments | [references/comments.md](references/comments.md) | 2 |
| Teams (PRO/ENTERPRISE) | [references/teams.md](references/teams.md) | 8 |
| Timesheet | [references/timesheet.md](references/timesheet.md) | 10 |
| Expenses | [references/expenses.md](references/expenses.md) | 4 |
| Notifications | [references/notifications.md](references/notifications.md) | 3 |
| Dashboard | [references/dashboard.md](references/dashboard.md) | 4 |
| Customer Portal | [references/customer-portal.md](references/customer-portal.md) | 5 |
| Orchestra Ledger | [references/orchestra-ledger.md](references/orchestra-ledger.md) | 16 |
| Health | [references/health.md](references/health.md) | 3 |

When the API changes, replace `references/openapi.yaml` and run `ruby scripts/gen-reference.rb` to rebuild these files. Then update the table above and the rules if something changed.
