# Customer Portal

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Endpoints for the customer-facing self-service portal. Customers submit and track their own tickets without a full account.

## GET /api/portal/info _(no auth)_

**Get portal configuration**

Returns the portal configuration for the current domain/subdomain.

Responses:
- 200 Successful response `{ success: boolean, data: { projectId: string, name: string, description: string, logoUrl: string nullable, allowAnonymous: boolean, requireApproval: boolean } }`
- 400 Bad request `{ success: boolean, error: string }`

## POST /api/portal/register _(no auth)_

**Register as portal customer**

Registers a customer account for the portal. Account requires approval by workspace staff.

Body (`application/json`):
- `name` string **required** — Customer full name
- `email` string **required** — Customer email address
- `password` string **required** — Account password
- `portalId` string **required** — Portal project ID

Responses:
- 201 Successful response `{ success: boolean, data: { userId: string, status: string, isNewMember: boolean, requiresApproval: boolean } }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/portal/tickets

**List customer tickets**

Returns tickets submitted by the authenticated portal customer.

Responses:
- 200 Successful response `{ success: boolean, data: { tickets: [{…}], pagination: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/portal/tickets

**Submit a ticket**

Creates a new support ticket from the customer portal.

Body (`application/json`):
- `title` string **required** — Issue title
- `description` string **required** — Detailed description
- `type` string enum(BUG|TASK|FEATURE_REQUEST|QUESTION) — Ticket type (defaults to the project's configured default ticket type; QUESTION when that default is not portal-offerable)

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, ticketNum: string, title: string, status: string, type: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/portal/tickets/{ticketId}/close

**Close a ticket**

Allows a portal customer to close their own ticket.

Parameters:
- `ticketId` (path) string **required** — Ticket ID

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, ticketNum: string, title: string, status: string, closedAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
