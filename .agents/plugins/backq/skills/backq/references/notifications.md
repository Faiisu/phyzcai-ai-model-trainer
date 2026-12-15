# Notifications

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Retrieve and mark notifications for the authenticated user.

## GET /api/notifications

**List notifications**

Returns paginated notifications for the authenticated user in the current workspace.

Parameters:
- `page` (query) number — Page number (default 1)
- `limit` (query) number — Items per page (default 20)
- `unreadOnly` (query) string — Return only unread notifications
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Responses:
- 200 Successful response `{ success: boolean, data: { notifications: [{…}], totalCount: integer, page: integer, limit: integer, totalPages: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/notifications/read

**Mark notifications as read**

Marks one or all notifications as read. Pass ids[] for selective marking, or all: true to mark all in the workspace.

Body (`application/json`):
- `ids` string — Array of notification IDs to mark read. Omit (or use all: true) to mark all as read.
- `all` string — Set true to mark all notifications in the workspace as read.

Responses:
- 200 Successful response `{ success: boolean, data: { updatedCount: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/notifications/unread-count

**Get unread notification count**

Returns the count of unread notifications for the bell badge.

Parameters:
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Responses:
- 200 Successful response `{ success: boolean, data: { count: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
