# Workspaces

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Manage workspaces — the top-level organizational unit. Each user gets a personal workspace on registration.

## GET /api/workspaces

**List all accessible workspaces**

Returns all workspaces the authenticated user can access (via direct membership, team membership, or project membership).

Responses:
- 200 Successful response `{ success: boolean, data: [{ id: string, name: string, slug: string, isPersonal: boolean, role: string, memberCount: integer, subscription: {…}, accessVia: string }] }`
- 401 Unauthorized `{ success: boolean, error: string }`

## POST /api/workspaces

**Create a workspace**

Creates a new workspace. Free plan users are limited to one free workspace.

Body (`application/json`):
- `name` string **required** — Workspace display name
- `slug` string **required** — Unique URL slug (lowercase, hyphens allowed)
- `plan` string enum(FREE|LITE|PRO|ENTERPRISE) — Subscription plan

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, name: string, slug: string, isPersonal: boolean, status: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/workspaces/{id}

**Get workspace details**

Returns full details of a specific workspace including members, settings, and subscription.

Parameters:
- `id` (path) string **required** — Workspace ID

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, name: string, slug: string, logoUrl: string nullable, status: string, isPersonal: boolean, createdAt: string, updatedAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## PATCH /api/workspaces/{id}

**Update workspace**

Updates workspace name, slug, or logo. Requires OWNER or ADMIN role in the workspace.

Parameters:
- `id` (path) string **required** — Workspace ID

Body (`application/json`):
- `name` string — New workspace name
- `slug` string — New URL slug

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, name: string, slug: string, logoUrl: string nullable, status: string, isPersonal: boolean } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/workspaces/current

**Get current workspace context**

Returns the workspace resolved from the `X-Workspace-Id` header or the `workspace-id` cookie.

Parameters:
- `X-Workspace-Id` (header) string — Workspace ID to resolve context for

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, name: string, slug: string, logoUrl: string nullable, status: string, isPersonal: boolean, role: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, data: string nullable, message: string }`

## GET /api/workspaces/{id}/members

**List workspace members**

Returns all members of a workspace with their roles.

Parameters:
- `id` (path) string **required** — Workspace ID

Responses:
- 200 Successful response `{ success: boolean, data: { activeMembers: [{…}], pendingInvitations: [object], seatUsage: {…}, userRole: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## POST /api/workspaces/{id}/leave

**Leave a workspace**

Removes the authenticated user from the workspace. Owners cannot leave; they must transfer ownership first.

Parameters:
- `id` (path) string **required** — Workspace ID

Responses:
- 201 Successful response `{ success: boolean, message: string }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, code: string }`

## POST /api/workspaces/{id}/transfer-ownership

**Transfer workspace ownership**

Transfers ownership of the workspace to another member. Only the current owner can do this.

Parameters:
- `id` (path) string **required** — Workspace ID

Body (`application/json`):
- `newOwnerId` string **required** — User ID of the new owner

Responses:
- 201 Successful response `{ success: boolean, message: string }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/workspaces/{id}/seats

**Get seat usage**

Returns the current seat count and limit for the workspace subscription.

Parameters:
- `id` (path) string **required** — Workspace ID

Responses:
- 200 Successful response `{ workspace: { id: string, name: string }, usage: { used: integer, limit: integer, remaining: integer, isAtLimit: boolean }, breakdown: { directMembers: integer, pendingInvitations: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/workspaces/{id}/subscription

**Get subscription details**

Returns the subscription plan, status, seat limit, and billing information for a workspace.

Parameters:
- `id` (path) string **required** — Workspace ID

Responses:
- 200 Successful response `{ success: boolean, subscription: { id: string, plan: string, status: string, seatLimit: integer, currentPeriodStart: string, currentPeriodEnd: string, workspace: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/workspaces/{id}/invoices

**List workspace invoices**

Returns the billing invoice history for a workspace.

Parameters:
- `id` (path) string **required** — Workspace ID

Responses:
- 200 Successful response `{ success: boolean, data: [{ id: string, invoiceNumber: string, status: string, baseFee: integer, seatCount: integer, extraSeats: integer, totalAmount: integer, periodStart: string, periodEnd: string }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/workspaces/{id}/teams

**List workspace teams**

Returns all teams belonging to the workspace.

Parameters:
- `id` (path) string **required** — Workspace ID

Responses:
- 200 Successful response `{ success: boolean, data: { teams: [{…}], totalTeams: integer, totalMembers: integer, workspacePlan: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/workspaces/{id}/sub-statuses

**List custom sub-statuses**

Returns custom sub-status definitions configured for the workspace.

Parameters:
- `id` (path) string **required** — Workspace ID

Responses:
- 200 Successful response `{ success: boolean, data: [{ id: string, key: string, label: string, color: string, description: string nullable, order: integer }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/workspaces/check-slug

**Check slug availability**

Checks whether a workspace slug is available for use.

Parameters:
- `slug` (query) string **required** — Slug to check

Responses:
- 200 Successful response `{ success: boolean, data: { available: boolean, slug: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, data: { available: boolean, slug: string, reason: string, suggestions: [string] } }`
