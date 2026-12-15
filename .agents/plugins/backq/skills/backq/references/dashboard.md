# Dashboard

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Aggregated metrics and analytics endpoints powering the dashboard views.

## GET /api/dashboard/summary

**Get dashboard summary**

Returns counts of open/in-progress/resolved tickets, overdue items, and recent activity.

Parameters:
- `projectId` (query) string — Scope summary to a specific project
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Responses:
- 200 Successful response `{ success: boolean, data: { open: integer, inProgress: integer, resolved: integer, closed: integer, overdue: integer, totalTickets: integer, recentActivity: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/dashboard/trends

**Get ticket trends**

Returns time-series data showing ticket creation and resolution trends.

Parameters:
- `days` (query) number — Number of days to include (default 30)
- `projectId` (query) string — Scope to specific project

Responses:
- 200 Successful response `{ success: boolean, data: [{ date: string, created: integer, resolved: integer, closed: integer }], meta: { startDate: string, endDate: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/dashboard/performance

**Get team performance metrics**

Returns resolution time, first-response time, and throughput metrics by team member.

Parameters:
- `dateFrom` (query) string — Start date
- `dateTo` (query) string — End date

Responses:
- 200 Successful response `{ success: boolean, data: [{ userId: string, name: string, resolved: integer, avgResolutionHours: number, avgFirstResponseHours: number, openCount: integer }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/dashboard/sla

**Get SLA compliance report**

Returns SLA breach counts and compliance rates by project and priority.

Parameters:
- `projectId` (query) string — Scope to specific project

Responses:
- 200 Successful response `{ success: boolean, data: { overall: {…}, byPriority: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
