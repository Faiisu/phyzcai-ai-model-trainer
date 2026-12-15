# Projects

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Manage projects within workspaces. All project endpoints require workspace context via the `X-Workspace-Id` header.

## GET /api/projects

**List projects**

Returns all projects in the current workspace. Workspace admins see all projects; members only see projects they belong to.

Parameters:
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Responses:
- 200 Successful response `{ success: boolean, projects: [{ id: string, name: string, key: string, description: string, createdAt: string }], workspace: { id: string, role: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## POST /api/projects

**Create a project**

Creates a new project in the workspace. Requires at least ADMIN role in the workspace.

Parameters:
- `X-Workspace-Id` (header) string **required** — Target workspace ID

Body (`application/json`):
- `name` string **required** — Project name
- `key` string **required** — Short uppercase project key (2–10 chars, e.g. API)
- `description` string — Project description

Responses:
- 201 Successful response `{ success: boolean, project: { id: string, name: string, key: string, description: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/projects/{id}

**Get project details**

Returns detailed information about a specific project including member list and settings.

Parameters:
- `id` (path) string **required** — Project ID

Responses:
- 200 Successful response `{ success: boolean, project: { id: string, name: string, key: string, description: string, defaultTicketType: string, createdAt: string, members: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/projects/{id}

**Update project**

Updates project name, description, or settings.

Parameters:
- `id` (path) string **required** — Project ID

Body (`application/json`):
- `name` string — New project name
- `description` string — New description

Responses:
- 200 Successful response `{ success: boolean, project: { id: string, name: string, key: string, description: string, updatedAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## DELETE /api/projects/{id}

**Delete project**

Soft-deletes a project (sets deletedAt). All associated tickets become inaccessible.

Parameters:
- `id` (path) string **required** — Project ID

Responses:
- 200 Successful response `{ success: boolean, message: string }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/projects/{id}/members

**List project members**

Returns all members of a project with their roles.

Parameters:
- `id` (path) string **required** — Project ID

Responses:
- 200 Successful response `{ success: boolean, members: [{ userId: string, role: string, joinedAt: string, user: {…} }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/projects/{id}/sprints

**List project sprints**

Returns all sprints for a project ordered by start date.

Parameters:
- `id` (path) string **required** — Project ID

Responses:
- 200 Successful response `{ success: boolean, data: [{ id: string, name: string, goal: string, startDate: string, endDate: string, status: string }] }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/projects/{id}/repository

**Get repository configuration**

Returns the Git repository configuration linked to this project.

Parameters:
- `id` (path) string **required** — Project ID

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, projectId: string, repoUrl: string, branch: string, provider: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/projects/{id}/documents

**List project documents**

Returns documents and folders in the project knowledge base.

Parameters:
- `id` (path) string **required** — Project ID
- `folderId` (query) string — Filter by folder ID

Responses:
- 200 Successful response `{ success: boolean, data: { folder: string nullable, documents: [{…}], subfolders: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
