# User Profile

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Manage the authenticated user's own profile, password, language preference, and theme.

## GET /api/user/profile

**Get current user profile**

Returns the authenticated user's profile including activity counts.

Responses:
- 200 Successful response `{ success: boolean, user: { id: string, name: string, email: string, role: string, avatarUrl: string nullable, createdAt: string, _count: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`

## PUT /api/user/profile

**Update user profile**

Updates the authenticated user's name and email.

Body (`application/json`):
- `name` string **required** — Display name
- `email` string **required** — Email address

Responses:
- 200 Successful response `{ success: boolean, user: { id: string, name: string, email: string, role: string, avatarUrl: string nullable } }`
- 401 Unauthorized `{ success: boolean, error: string }`

## PUT /api/user/password

**Change password**

Changes the authenticated user's password. Requires the current password for verification.

Body (`application/json`):
- `currentPassword` string **required** — Current password
- `newPassword` string **required** — New password (min 6 characters)
- `confirmPassword` string **required** — Must match newPassword

Responses:
- 200 Successful response `{ success: boolean, message: string }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/user/language

**Update language preference**

Sets the UI language preference for the authenticated user.

Body (`application/json`):
- `language` string enum(en|th) **required** — Language code

Responses:
- 200 Successful response `{ success: boolean, message: string, user: { id: string, name: string, email: string, language: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## PATCH /api/user/theme

**Update theme preference**

Sets the UI theme (light/dark/system) for the authenticated user.

Body (`application/json`):
- `theme` string enum(light|dark|system) **required** — Theme preference

Responses:
- 200 Successful response `{ success: boolean, message: string, user: { id: string, name: string, email: string, theme: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
