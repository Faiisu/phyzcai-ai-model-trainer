# Authentication

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Register new accounts and manage authentication sessions.

## POST /api/auth/register _(no auth)_

**Register a new user account**

Creates a new user account and automatically creates a personal workspace for the user. Returns the created user object.

Body (`application/json`):
- `name` string **required** — Full name of the user
- `email` string **required** — Email address (must be unique)
- `password` string **required** — Password (min 6 characters)
- `language` string — Preferred language code (en or th)

Responses:
- 201 Successful response `{ success: boolean, message: string, user: { id: string, name: string, email: string, role: string, language: string, createdAt: string } }`
- 400 Bad request `{ error: string }`

## POST /api/auth/signin _(no auth)_

**Sign in (NextAuth credentials)**

Sign in using the NextAuth.js credentials provider. Use the standard NextAuth flow or the JSON body approach for API access.

Body (`application/json`):
- `email` string **required** — Registered email address
- `password` string **required** — Account password

Responses:
- 201 Successful response `{ url: string, ok: boolean }`
- 400 Bad request `{ error: string }`
