# API Tokens

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Create and manage personal API tokens for programmatic access. Tokens use the `bq_` prefix.

## GET /api/me

**Identify the token owner**

Returns the user who owns the credential used for this request. Use it to verify which account an API token belongs to. When authenticated with a `bq_` token, the response also includes that token's metadata (name, prefix, created/last-used/expiry timestamps). Works with both Bearer-token and session-cookie authentication. Raw token values are never returned.

Responses:
- 200 Successful response `{ success: boolean, data: { authMethod: string, user: {…}, token: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string }`

## GET /api/user/tokens

**List API tokens**

Returns all API tokens belonging to the authenticated user. Token values are not returned after creation.

Responses:
- 200 Successful response `{ success: boolean, data: [{ id: string, name: string, lastUsedAt: string nullable, expiresAt: string nullable, createdAt: string }] }`
- 401 Unauthorized `{ success: boolean, error: string }`

## POST /api/user/tokens

**Create an API token**

Creates a new API token. The full token value (prefixed with `bq_`) is returned only once in the response.

Body (`application/json`):
- `name` string **required** — Descriptive token name
- `expiresInDays` number — Token expiry in days (1–365). Omit for no expiry.

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, name: string, token: string, expiresAt: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`

## DELETE /api/user/tokens/{id}

**Delete an API token**

Revokes and permanently deletes an API token by its ID.

Parameters:
- `id` (path) string **required** — Token ID

Responses:
- 200 Successful response `{ success: boolean, message: string }`
- 401 Unauthorized `{ success: boolean, error: string }`
