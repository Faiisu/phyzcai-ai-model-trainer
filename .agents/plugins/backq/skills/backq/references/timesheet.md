# Timesheet

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Track time entries, manage timers, and handle timesheet approval workflows.

## GET /api/timesheet/entries

**List time entries**

Returns time entries for the authenticated user within the workspace supplied via the `X-Workspace-Id` header. Workers see only their own entries; workspace admins and platform ADMINs see all entries. When `projectId` is provided and the caller has project-level view permission, all entries for that project are returned. Supports `Authorization: Bearer bq_…` bearer-token auth for agent use.

Parameters:
- `startDate` (query) string — Start date filter (ISO 8601 or parseable date)
- `endDate` (query) string — End date filter (ISO 8601 or parseable date)
- `projectId` (query) string — Filter by project ID (requires view permission on that project)
- `ticketId` (query) string — Filter by ticket ID
- `source` (query) string — Filter by entry source: MANUAL | TIMER | GIT_COMMIT | CALENDAR_SYNC
- `billableOnly` (query) string — When true, return only billable entries
- `includeOverlap` (query) string — Include overlapping entries (default true)
- `X-Workspace-Id` (header) string **required** — Workspace ID (required — entries are workspace-scoped)

Responses:
- 200 Successful response `{ success: boolean, data: { entries: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/timesheet/entries

**Log a time entry**

Creates a manual time entry against a project the caller is a member of. The workspace is resolved from the `X-Workspace-Id` header (required for the LITE+ feature gate check). `startTime` and `endTime` must be ISO 8601 datetime strings; the server derives `durationMinutes` automatically. `endTime` must be after `startTime`; maximum span for non-leave projects is 24 hours (enforced after project type is resolved). `status` defaults to DRAFT. Workspace admins may pass `userId` to log on behalf of another project member. Supports `Authorization: Bearer bq_…` bearer-token auth — the canonical path for agent use.

Parameters:
- `X-Workspace-Id` (header) string **required** — Workspace ID (required for plan feature gate)

Body (`application/json`):
- `projectId` string **required** — Project ID to log time against (required)
- `startTime` string **required** — Start datetime (ISO 8601, e.g. 2024-01-15T09:00:00.000Z)
- `endTime` string **required** — End datetime (ISO 8601). Must be after startTime.
- `ticketId` string — Primary ticket ID to associate (optional)
- `linkedTicketIds` string — Additional ticket IDs to link (optional)
- `description` string — Work description (max 50 000 chars)
- `isBillable` string — Whether time is billable. Defaults to project billing config.
- `status` string enum(DRAFT|SUBMITTED|PENDING|APPROVED|REJECTED) — Entry status: DRAFT | SUBMITTED | PENDING | APPROVED | REJECTED. Defaults to DRAFT.
- `userId` string — Target user ID — workspace admins only; logs time on behalf of another project member.

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, userId: string, projectId: string, ticketId: string, startTime: string, endTime: string, durationMinutes: integer, description: string, isBillable: boolean, status: string, source: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/timesheet/entries/{id}

**Get a time entry by ID**

Returns a single time entry by its ID. The owner can always view their own entry. Project admins and workspace admins can view entries they manage. Supports `Authorization: Bearer bq_…` bearer-token auth.

Parameters:
- `id` (path) string **required** — Time entry CUID

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, userId: string, projectId: string, ticketId: string, startTime: string, endTime: string, durationMinutes: integer, description: string, isBillable: boolean, status: string, source: string, createdAt: string, updatedAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/timesheet/entries/{id}

**Update a time entry**

Partially updates a time entry. All fields are optional. If both `startTime` and `endTime` are provided, `endTime` must be after `startTime`. Entries in SUBMITTED, APPROVED, or PROJECT_APPROVED status can only be edited by workspace admins (regular workers get 403 "cannot edit an entry that has been submitted or approved"). Setting `status` to SUBMITTED triggers a Level-1 (PM) approval email dispatch (best-effort). Workspace admins may set `userId` to reassign ownership; target must be a project member. Supports `Authorization: Bearer bq_…` bearer-token auth.

Parameters:
- `id` (path) string **required** — Time entry CUID

Body (`application/json`):
- `projectId` string — Change the associated project (optional)
- `startTime` string — New start datetime (ISO 8601)
- `endTime` string — New end datetime (ISO 8601). Must be after startTime when both supplied.
- `description` string — Updated description (max 50 000 chars)
- `ticketId` string — Primary ticket ID (nullable)
- `linkedTicketIds` string — Updated ticket links
- `isBillable` string — Billing flag
- `status` string enum(DRAFT|SUBMITTED|PENDING|APPROVED|REJECTED) — New status: DRAFT | SUBMITTED | PENDING | APPROVED | REJECTED
- `userId` string — Reassign owner (workspace admins only; target must be a project member)

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, userId: string, projectId: string, durationMinutes: integer, description: string, status: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## DELETE /api/timesheet/entries/{id}

**Delete a time entry**

Permanently deletes a time entry. The same permission rules as PATCH apply: entries in SUBMITTED, APPROVED, or PROJECT_APPROVED status cannot be deleted by regular workers (403). Platform ADMINs and workspace admins can delete any entry in the workspace. Returns `{ success: true }` on success. Supports `Authorization: Bearer bq_…` bearer-token auth.

Parameters:
- `id` (path) string **required** — Time entry CUID

Responses:
- 200 Successful response `{ success: boolean }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/timesheet/timer

**Get active timer**

Returns the currently running timer for the authenticated user, or null if no timer is active.

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, startedAt: string, description: string, ticketId: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`

## POST /api/timesheet/timer

**Start / stop timer**

Starts a new timer or stops the current one. Only one timer can be active at a time.

Body (`application/json`):
- `action` string enum(start|stop) **required** — Action to perform
- `ticketId` string — Ticket to track time against (required for start)
- `description` string — What you are working on

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, startedAt: string, description: string, ticketId: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/timesheet/approval

**List pending timesheet approvals**

Returns timesheets pending approval. Only accessible to managers and admins.

Responses:
- 200 Successful response `{ success: boolean, data: { view: string, level: integer, users: [{…}], totalUsers: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/timesheet/periods

**List timesheet periods**

Returns submitted timesheet periods for the current user.

Responses:
- 200 Successful response `{ success: boolean, data: { periods: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/timesheet/reports

**Get timesheet reports**

Returns aggregated timesheet data for reporting. Managers can view reports for their team.

Parameters:
- `dateFrom` (query) string **required** — Report start date
- `dateTo` (query) string **required** — Report end date
- `groupBy` (query) string — Group results by: user, project, ticket

Responses:
- 200 Successful response `{ success: boolean, data: { totalMinutes: integer, totalUsers: integer, totalProjects: integer, rows: [{…}], filterOptions: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
