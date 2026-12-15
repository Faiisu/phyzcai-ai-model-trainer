# Ticket rules for backq

Rules for creating and changing tickets through this skill. They apply on top of the API rules in SKILL.md. The endpoint details are in [tickets.md](tickets.md) and [comments.md](comments.md).

## Before any write

1. **Target workspace.** Every ticket call that lists or creates needs `-w <workspaceId>`. If the user has more than one workspace and hasn't named one, ask which.
2. **Target project by ID.** Find the project with `GET /api/projects -w WS`. Match the user's words to the project `key` (e.g. `PHYZRA`) or `name`. Use its `id` as `projectId`. If nothing matches or two match, ask. Never guess.
3. **Target ticket by ID.** A key like `API-42` is not an ID. Resolve it with `GET /api/tickets/search -q q=API-42` and use `tickets[].id`. Read the ticket before you change it, so you know its current status, assignees and comments.

## Creating a ticket

- **Create only when asked.** Don't open tickets on your own initiative.
- Send `projectId`, `title` and `description`. `description` is required, so write one from what the user gave you. Don't send an empty string. If the user gave nothing beyond a title, ask for the details before you create.
- `title`: follow the naming rules below.
- `priority`: `LOW|MEDIUM|HIGH|CRITICAL`. `type`: `BUG|TASK|FEATURE_REQUEST|QUESTION|EPIC`. Set them only when the user says so or the description makes it plain. Otherwise leave them at the default and say so in your reply.
- After creating, report the new ticket's `ticketNum`, `id`, project and title.

## Naming tickets

Format: `[Scope] Verb object`, for example `[Cloud] Design edge management system`.

1. **Scope in brackets, first.** The scope is the part of the system the ticket touches, such as `Cloud`, `Edge`, `Frontend`, `Design System`, or a model name like `KWS`. Use one spelling per scope in a project, with the same capitals every time. Check the project's existing titles and reuse their scope. Never write `[cloud]` when the project already uses `[Cloud]`.
2. **Start the description with a verb in the imperative**: Design, Implement, Redesign, Add, Fix, Improve, Remove. For a bug, name the symptom instead: `[Cloud] Dashboard fails to load after login`.
3. **Sentence case after the scope.** Capitalise only the first word and proper nouns and product names.
4. **Keep names and terms as the user wrote them.** Don't translate or rephrase them.
5. **Length.** Aim for under 80 characters. No trailing period and no trailing spaces.
6. **Leave out status, priority, type and dates.** Those belong in their own fields.
7. **No scope known?** If the project has no tickets to copy from and the user gives no scope, leave out the bracket and ask the user whether to add one.

## Changing a ticket

- Send only the fields the user asked to change. `PATCH` leaves the other fields alone.
- **Status.** Use `OPEN|IN_PROGRESS|RESOLVED|CLOSED|ON_HOLD`. For projects with custom status keys, use `projectStatusKey` as described in the PATCH reference. Do not close or resolve a ticket the user didn't ask to close or resolve.
- **Assignees.** `assigneeIds` is an array, and the first entry is the lead. An empty array clears every assignee, so send `[]` only when the user asks to unassign everyone. Send real JSON arrays and booleans, not strings.
- **Priority and type.** Change them only on the user's order.
- **Reversible first.** To hide a ticket, use `POST /api/tickets/{id}/archive {"archived":true}`. Never delete it. Deleting is permanent and needs a clear yes in chat (see SKILL.md).

## Comments on a ticket

- A comment is public unless you send `"isInternal": true`. The reporter (the customer) can see public comments.
- Before you post a **public** comment, show the user the exact text and wait for a yes. A request that already names the exact text counts as the yes.
- If the user asks for a note for the team, or does not say who should see it, post it as `isInternal: true`.
- When you change status and also leave a note, make the note internal unless the user asks otherwise. Example: `PATCH {"status":"RESOLVED"}`, then `POST /comments {"content":"...","isInternal":true}`.

## After every write

- Read the ticket back with `GET /api/tickets/{id}` and check that the changed field now holds the value you sent. Report what you read, not what you sent.
- If a call fails, report the HTTP code and the `error` text exactly as returned. Don't guess the cause and don't retry the same call without a change.

## Reporting

- Give the ticket key or `ticketNum`, the project key and the change in one line each.
- Say so when a value was left at its default or inferred.
