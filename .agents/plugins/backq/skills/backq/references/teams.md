# Teams

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Manage teams within workspaces. Teams require a PRO or ENTERPRISE plan.

## GET /api/teams

**List teams**

Returns teams the user belongs to. Admins see all teams.

Responses:
- 200 Successful response `{ success: boolean, data: [{ id: string, name: string, description: string nullable, workspace: {…}, _count: {…} }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/teams

**Create a team**

Creates a new team in a workspace. Requires workspace OWNER or ADMIN role and PRO/ENTERPRISE plan.

Body (`application/json`):
- `name` string **required** — Team name (max 100 chars)
- `description` string — Team description
- `workspaceId` string **required** — Workspace this team belongs to

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, name: string, description: string nullable, workspaceId: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/teams/{id}

**Get team details**

Returns detailed information about a team including members and project assignments.

Parameters:
- `id` (path) string **required** — Team ID

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, name: string, description: string nullable, workspaceId: string, members: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/teams/{id}

**Update team**

Updates team name or description.

Parameters:
- `id` (path) string **required** — Team ID

Body (`application/json`):
- `name` string — New team name
- `description` string — New description

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, name: string, description: string nullable, workspaceId: string, updatedAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## DELETE /api/teams/{id}

**Delete team**

Deletes a team and removes all member associations.

Parameters:
- `id` (path) string **required** — Team ID

Responses:
- 200 Successful response `{ success: boolean, data: { message: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/teams/{id}/members

**List team members**

Returns all members of a team.

Parameters:
- `id` (path) string **required** — Team ID

Responses:
- 200 Successful response `{ success: boolean, data: [{ id: string, userId: string, teamId: string, joinedAt: string, user: {…} }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/teams/{id}/members

**Add team member**

Adds a user to the team.

Parameters:
- `id` (path) string **required** — Team ID

Body (`application/json`):
- `userId` string **required** — User ID to add

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, userId: string, teamId: string, joinedAt: string, user: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/teams/search

**Search teams**

Searches for teams by name. Returns teams accessible to the current user.

Parameters:
- `q` (query) string **required** — Search query

Responses:
- 200 Successful response `{ teams: [{ id: string, name: string, description: string nullable, workspace: {…}, _count: {…} }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
