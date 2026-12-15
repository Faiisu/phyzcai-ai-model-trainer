# Comments

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Edit and delete individual comments.

## PATCH /api/comments/{id}

**Update a comment**

Updates an existing comment. At least one of content / format must be supplied (sending neither is a 400). Only the comment author or an admin can edit, and the caller must still be a member of the comment's project — a direct ProjectMember row or a team OWNER/MEMBER assignment both count (BQ-527 round 3). Ex-members get 403.

Parameters:
- `id` (path) string **required** — Comment ID

Body (`application/json`):
- `content` string — New comment content (non-empty). Optional, but at least one of content / format is required.
- `format` string — Comment body format: PLAIN | MARKDOWN. Optional, but at least one of content / format is required.

Responses:
- 200 Successful response `{ success: boolean, comment: { id: string, content: string, isInternal: boolean, updatedAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## DELETE /api/comments/{id}

**Delete a comment**

Permanently deletes a comment. Only the comment author or an admin can delete.

Parameters:
- `id` (path) string **required** — Comment ID

Responses:
- 200 Successful response `{ success: boolean, message: string }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
