# Tickets

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Core ticketing system. Create, update, search, and manage tickets. All list endpoints require workspace context.

## GET /api/tickets

**List tickets**

Returns paginated tickets in the current workspace with optional filters. Feature 624 — each ticket includes `_count.subTasks`, the count of DIRECT sub-tasks only (archived sub-tasks included; deeper descendants not counted), alongside the existing `_count.comments` / `_count.attachments`. Each ticket also includes `parent` — `{ ticketNum, project: { key } }` when the ticket has a parent, or `null` when it has none.

Parameters:
- `projectId` (query) string — Filter by project
- `status` (query) string — Filter by status: OPEN, IN_PROGRESS, RESOLVED, CLOSED
- `priority` (query) string — Filter by priority: LOW, MEDIUM, HIGH, CRITICAL
- `type` (query) string — Filter by type: BUG, FEATURE_REQUEST, TASK, QUESTION, EPIC
- `assigneeId` (query) string — Filter by assignee user ID
- `reporterId` (query) string — Filter by reporter user ID
- `search` (query) string — Full-text search on title and description
- `sprintId` (query) string — Filter by sprint ID
- `includeArchived` (query) string — Include archived tickets (default: false)
- `isOverdue` (query) string — Filter overdue tickets only
- `dateFrom` (query) string — Filter by creation date from (ISO 8601)
- `dateTo` (query) string — Filter by creation date to (ISO 8601)
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Responses:
- 200 Successful response `{ success: boolean, tickets: [{ id: string, ticketNum: string, title: string, status: string, priority: string, type: string, createdAt: string, reporter: {…}, assignee: string nullable, _count: {…}, parent: {…} }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets

**Create a ticket**

Creates a new ticket in the specified project.

Parameters:
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Body (`application/json`):
- `projectId` string **required** — Parent project ID
- `title` string **required** — Ticket title
- `description` string **required** — Ticket description (supports markdown)
- `priority` string enum(LOW|MEDIUM|HIGH|CRITICAL) — Priority level
- `type` string enum(BUG|TASK|FEATURE_REQUEST|QUESTION|EPIC) — Ticket type
- `assigneeId` string — Assigned user ID
- `dueDate` string — Due date (ISO 8601)
- `storyPoints` number — Story point estimate
- `sprintId` string — Sprint ID to assign ticket to
- `module` string — Module/component name
- `releaseVersion` string — Target release version

Responses:
- 201 Successful response `{ success: boolean, ticket: { id: string, ticketNum: string, title: string, description: string, status: string, priority: string, type: string, projectId: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/{id}

**Get ticket details**

Returns full ticket details including comments, attachments, activity log, and SLA status. `comments` holds the NEWEST 20 visible comments (ascending); `commentsHasMore` is true when older ones exist (page back with GET /api/tickets/[id]/comments?before=) and `_count.comments` is the visible total. Feature 624 — the ticket includes `_count.subTasks`, the count of DIRECT sub-tasks only (archived sub-tasks included; deeper descendants not counted), alongside the existing `_count.comments` / `_count.attachments`. It also includes `parent` — `{ ticketNum, project: { key } }` when the ticket has a parent, or `null` when it has none.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, ticket: { id: string, ticketNum: string, title: string, description: string, status: string, priority: string, type: string, createdAt: string, reporter: {…}, assignee: string nullable, comments: [object], commentsHasMore: boolean, attachments: [object], _count: {…}, parent: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/tickets/{id}

**Update a ticket**

Updates ticket fields. All fields are optional — only provided fields are updated. Status changes trigger automatic SLA recalculation and activity log entries.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `title` string — New title
- `description` string — New description
- `status` string enum(OPEN|IN_PROGRESS|RESOLVED|CLOSED|ON_HOLD) — New status
- `subStatus` string — Custom sub-status key (e.g. "waiting_customer", "code_review"). Set to null to clear. Available sub-statuses can be fetched from GET /api/workspaces/[id]/sub-statuses
- `priority` string enum(LOW|MEDIUM|HIGH|CRITICAL) — New priority
- `type` string enum(BUG|TASK|FEATURE_REQUEST|QUESTION|EPIC) — Ticket type
- `assigneeId` string — New assignee user ID (null to unassign). Ignored when assigneeIds is present.
- `assigneeIds` string — Ordered array of assignee user IDs (element 0 = primary/lead). Empty array clears all assignees. When present wins over assigneeId. Feature 251.
- `dueDate` string — New due date (ISO 8601, null to clear)
- `storyPoints` number — Story point estimate (null to clear)
- `originalEstimate` integer — Original time estimate in minutes (null to clear)
- `sprintId` string — Sprint ID to assign ticket to (null to remove from sprint)
- `module` string — Module/component name (null to clear)
- `releaseVersion` string — Target release version (null to clear)
- `projectStatusKey` string — Custom project status key (feature 133). Requires the project to have custom statuses enabled (else 400 project_statuses_not_enabled); validates against the project's active status rows and derives the built-in status enum. null clears it.
- `projectPriorityKey` string — Custom project priority option key (feature 234). Validates against the project's active priority options. null clears it.
- `projectTypeKey` string — Custom project type option key (feature 234). Validates against the project's active type options. null clears it.
- `order` integer — Manual display order value (feature 169). Free-form integer, duplicates allowed. null clears it.

Responses:
- 200 Successful response `{ success: boolean, data: { ticket: {…}, smartTimesheet: string nullable, timerAutoStopped: boolean } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## DELETE /api/tickets/{id}

**Delete a ticket**

Permanently deletes a ticket and all associated data (comments, attachments, activity logs).

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, message: string }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/tickets/search

**Search tickets**

Lightweight ticket search for linking/autocomplete. Searches by title or ticket key (e.g. PROJ-42).

Parameters:
- `q` (query) string **required** — Search query (min 2 characters)
- `excludeId` (query) string — Ticket ID to exclude from results
- `limit` (query) number — Max results (default 10, max 20)

Responses:
- 200 Successful response `{ tickets: [{ id: string, ticketNum: string, title: string, status: string, priority: string, type: string }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/{id}/comments

**List ticket comments**

Returns one page of a ticket's comments, always ordered by createdAt ascending. With no parameters: the NEWEST 20. `before` pages back (the newest `limit` comments older than it); `since` pages forward (the OLDEST `limit` comments newer than it — a poller passes the last createdAt it holds and never skips a burst). `data.hasMore` is true when another page exists in the same direction. `since` and `before` take an ISO-8601 instant (at least `YYYY-MM-DDTHH:MM`) and cannot be combined; an invalid parameter returns 400. Each comment has the shape the ticket page renders: `user` { id, name, email, role, avatarUrl }, `reactions` [{ emoji, userId, user }], `promotedTicket`, and its `attachments`. CUSTOMER-role callers only see non-internal comments (isInternal: false); WORKER/ADMIN see all. Access gate: ADMIN bypass or project membership — 403/404 semantics match the full-ticket route.

Parameters:
- `id` (path) string **required** — Ticket ID
- `limit` (query) number — Page size, integer 1–500 (default 20)
- `before` (query) string — ISO-8601 instant (YYYY-MM-DDTHH:MM…); the newest `limit` comments with createdAt before it (page back)
- `since` (query) string — ISO-8601 instant (YYYY-MM-DDTHH:MM…); the oldest `limit` comments with createdAt after it (page forward). Not with `before`

Responses:
- 200 Successful response `{ success: boolean, data: { comments: [{…}], hasMore: boolean } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/comments

**Add a comment**

Adds a comment to a ticket. Internal comments are visible only to workers and admins.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `content` string **required** — Comment content (supports markdown)
- `isInternal` string — Mark as internal note (workers/admins only)

Responses:
- 201 Successful response `{ success: boolean, comment: { id: string, content: string, isInternal: boolean, createdAt: string, author: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/{id}/attachments

**List attachments**

Returns all file attachments on a ticket.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, data: { attachments: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/attachments

**Upload attachment**

Uploads a file attachment to a ticket. Supported formats: images, PDFs, documents. Max 10 MB.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`multipart/form-data`):
- `file` string **required** — File to upload (max 10 MB)

Responses:
- 201 Successful response `{ success: boolean, attachment: { id: string, filename: string, fileUrl: string, fileSize: integer, mimeType: string, createdAt: string, downloadUrl: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## DELETE /api/tickets/{id}/attachments

**Delete an attachment from a ticket**

Permanently deletes a single ticket attachment from storage and the database. Requires confirmDelete: true in the request body. Permitted for the uploader, project ADMIN/PROJECT_MANAGER, or system ADMIN. Storage-delete failures are non-fatal and reported in warnings[].

Parameters:
- `id` (path) string **required** — Ticket ID
- `attachmentId` (query) string **required** — ID of the attachment to delete

Body (`application/json`):
- `confirmDelete` string **required** — Must be literal true — defensive guard against accidental deletes

Responses:
- 200 Successful response `{ success: boolean, message: string, warnings: [object] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/tickets/{id}/attachments

**Rename an attachment**

Renames a single ticket attachment. `filename` is the ONLY mutable field — the body schema is strict, so a payload carrying mimeType / fileUrl / fileSize / ticketId / commentId is rejected with 400 and nothing is written. The new name is passed through the same sanitizer as upload (path separators and NULs stripped, characters outside [a-zA-Z0-9._-] and Thai collapsed to _, truncated to 255). The file EXTENSION is locked: renaming report.pdf → report.mp4 is a 400, because client-side type detection keys off both filename and mimeType. An extension-less name may only be renamed to another extension-less name. Permitted for the uploader, project ADMIN/PROJECT_MANAGER, or system ADMIN (identical gate to DELETE). The attachment must belong to the ticket in the URL, else 404. No confirmation flag is required — a rename touches no bytes and is replayable from its ATTACHMENT_RENAMED activity-log row; renaming to the current name is a 200 no-op that writes no log row.

Parameters:
- `id` (path) string **required** — Ticket ID that owns the attachment
- `attachmentId` (query) string **required** — ID of the attachment to rename

Body (`application/json`):
- `filename` string **required** — New filename. Must be non-blank and keep the current extension. Sanitized server-side; unknown body keys are rejected.

Responses:
- 200 Successful response `{ success: boolean, attachment: { id: string, filename: string, fileUrl: string, fileSize: integer, mimeType: string, createdAt: string, downloadUrl: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/{id}/time-entries

**List time entries**

Returns all time log entries linked to this ticket.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, data: { entries: [{…}], summary: {…}, visibility: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/{id}/checklist

**Get checklist items**

Returns all checklist items for a ticket, ordered by their display order.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, items: [{ id: string, content: string, completed: boolean, order: integer, assignee: string nullable }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/checklist

**Add a checklist item**

Adds a simple item or a linked-ticket item to a ticket checklist (singular `/checklist` endpoint — the flat legacy surface). Supports bulk creation via `titles[]`. The target checklist can be specified via `checklistId`; if omitted, falls back to the first checklist, auto-creating one named "Checklist" if none exists. Requires project worker/admin or ticket reporter.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `title` string — Item text for a simple item (mutually exclusive with titles[] and linkedTicketId)
- `titles` string — Array of item texts for bulk creation
- `linkedTicketId` string — Ticket ID to link as a sub-task item
- `checklistId` string — Target checklist ID (defaults to first / auto-created)
- `ownerId` string — User ID to assign as item owner (simple items only)

Responses:
- 201 Successful response `{ success: boolean, item: { id: string, title: string, completed: boolean, order: integer, owner: string nullable } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/archive

**Archive / unarchive a ticket**

Toggles the archived state of a ticket. Archived tickets are hidden from default list views.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `archived` string **required** — true to archive, false to unarchive

Responses:
- 201 Successful response `{ success: boolean, ticket: { id: string, ticketNum: string, title: string, status: string, archivedAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## DELETE /api/tickets/{id}/archive

**Restore (unarchive) a ticket**

Restores an archived ticket back to its previous status. Returns 400 if the ticket is not currently archived. Requires ADMIN or project WORKER with access.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, ticket: { id: string, ticketNum: string, title: string, status: string, archivedAt: string nullable } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/{id}/watch

**Get ticket watchers**

Returns the list of watchers for a ticket and whether the authenticated user is currently watching. Requires project access.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, data: { watchers: [{…}], watcherCount: integer, isWatching: boolean } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/watch

**Watch / unwatch a ticket**

Subscribes or unsubscribes the authenticated user to notifications for a ticket.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `watching` string **required** — true to watch, false to unwatch

Responses:
- 201 Successful response `{ success: boolean, data: { watching: boolean, watcherCount: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/tickets/{id}/deadlines

**Update ticket deadlines**

Manually sets SLA deadline fields (expectedFirstResponse, expectedResolution) for a TASK, FEATURE_REQUEST or EPIC ticket. BUG and QUESTION tickets have immutable SLA-calculated deadlines and will return 403. Requires ADMIN or project member (worker) role.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `expectedFirstResponse` string — Expected first-response deadline (ISO 8601, null to clear)
- `expectedResolution` string — Expected resolution deadline (ISO 8601, null to clear)

Responses:
- 200 Successful response `{ success: boolean, ticket: { id: string, expectedFirstResponse: string, expectedResolution: string, updatedAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/ai/retrigger

**Re-trigger AI processing**

Re-triggers the AI agent to process a ticket. Only available to workers and admins.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 201 Successful response `{ success: boolean, message: string }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/bulk-move

**Bulk-move tickets to a column**

Trello-style "move all cards in column": atomically moves a set of tickets to a target status/column. Reversible — same endpoint runs the inverse move. Tickets the actor cannot edit are skipped and reported in skipped[]. Requires confirmMove: true. Feature 202.

Parameters:
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Body (`application/json`):
- `ticketIds` string **required** — Array of ticket IDs to move
- `targetColumnId` string **required** — Target column identifier (status key or project status key)
- `confirmMove` string **required** — Must be literal true — defensive guard against accidental bulk moves

Responses:
- 201 Successful response `{ success: boolean, data: { moved: integer, skipped: [object], warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/bulk-delete

**Bulk-delete tickets**

Permanently (hard) deletes up to 100 tickets. Destructive and irreversible — all associated comments, attachments, checklists and activity logs are cascade-deleted. Requires ADMIN/OWNER role and confirmDelete: true. Tickets with live timesheet activity are skipped and reported. Feature 184.

Parameters:
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Body (`application/json`):
- `ticketIds` string **required** — Array of ticket IDs to delete (max 100)
- `confirmDelete` string **required** — Must be literal true — defensive guard for destructive operation

Responses:
- 201 Successful response `{ success: boolean, data: { deleted: integer, skipped: [object], warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/export

**Export tickets as CSV**

Builds and returns a CSV of the requested tickets scoped to the caller's workspace visibility. Pass the ticket IDs from the current list view or a checkbox selection. Max 10,000 IDs. Gaps between requested vs resolved IDs are reported in warnings[]. Feature 180.

Parameters:
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Body (`application/json`):
- `ticketIds` string **required** — Array of ticket IDs to export (min 1, max 10000)

Responses:
- 201 Successful response `{ success: boolean, data: { csv: string, filename: string, count: integer, warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/bulk-import/template

**Download bulk-import CSV template**

Returns a CSV template file with the required column headers for ticket bulk import.

Responses:
- 200 Successful response `{ success: boolean, data: { csv: string, filename: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/bulk-import/preview

**Preview bulk-import CSV**

Parses and validates a CSV file for bulk ticket import without writing any rows. Returns parsed rows with per-row validation results so the user can review before committing.

Body (`multipart/form-data`):
- `file` string **required** — CSV file to import (max size enforced server-side)
- `projectId` string **required** — Target project ID

Responses:
- 201 Successful response `{ success: boolean, data: { rows: [{…}], totalRows: integer, validRows: integer, invalidRows: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/bulk-import/commit

**Commit bulk-import**

Creates tickets from a previously previewed/validated CSV import. Only valid rows are created; invalid rows are skipped and reported in skipped[].

Body (`application/json`):
- `rows` string **required** — Parsed rows from the preview step (validated rows only)
- `projectId` string **required** — Target project ID

Responses:
- 201 Successful response `{ success: boolean, data: { created: integer, skipped: [{…}], warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/{id}/checklists

**List checklists**

Returns all checklists (with their items) for a ticket. Feature 146.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, data: { checklists: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/checklists

**Create checklist**

Creates a new empty checklist on a ticket. Requires project worker/admin role or ticket reporter. Feature 146.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `title` string **required** — Checklist title

Responses:
- 201 Successful response `{ success: boolean, data: { checklist: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/tickets/{id}/custom-field-values

**Get custom field values**

Returns all stored custom field values for a ticket, joined to their field definitions (including values for now-inactive fields). Feature 232.

Parameters:
- `id` (path) string **required** — Ticket ID

Responses:
- 200 Successful response `{ success: boolean, data: { values: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/tickets/{id}/custom-field-values

**Upsert custom field values**

Upserts one or more custom field values for a ticket. Values for missing, inactive, or wrong-project fields are skipped and surfaced in warnings[]. Feature 232.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `customFieldValues` string **required** — Array of { fieldId, value } pairs to upsert

Responses:
- 200 Successful response `{ success: boolean, data: { updated: integer, warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/tags

**Attach tag to ticket**

Attaches a tag to a ticket by ID or creates and attaches a new tag by name. All tag IDs must belong to the ticket's project. Feature 168.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `tagId` string — Existing tag ID to attach
- `name` string — Tag name for inline create-and-attach
- `color` string — Hex color for inline-created tag (optional)

Responses:
- 201 Successful response `{ success: boolean, data: { tag: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/tickets/{id}/clone

**Clone a ticket**

Creates a Jira-style copy of a ticket. Copies editable fields, parent link and checklist structure (items reset to unchecked). Status resets to default OPEN. Comments, attachments, activity history, watchers and time entries are NOT copied. Feature 174.

Parameters:
- `id` (path) string **required** — Source ticket ID

Responses:
- 201 Successful response `{ success: boolean, data: { ticket: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/tickets/{id}/schedule

**Update ticket planning fields**

Writes only task-planning fields: planStartDate, planEndDate, planDurationDays, progress, isMilestone, isLocked. Never touches SLA deadline fields (use PATCH /api/tickets/[id]/deadlines for those). Locked tasks refuse date/duration/progress changes until unlocked. Feature 236.

Parameters:
- `id` (path) string **required** — Ticket ID

Body (`application/json`):
- `planStartDate` string — Plan start date (ISO 8601, null to clear)
- `planEndDate` string — Plan end date (ISO 8601, null to clear)
- `planDurationDays` number — Planned duration in days (null to clear)
- `progress` number — Completion percentage 0–100 (null to clear)
- `isMilestone` string — Mark as milestone
- `isLocked` string — Lock/unlock the task planning fields

Responses:
- 200 Successful response `{ success: boolean, data: { ticket: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
