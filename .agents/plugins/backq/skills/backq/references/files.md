# Files

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Download and manage file attachments. The download route provides authenticated, access-checked delivery of attachment bytes.

## GET /api/attachments/{id}/download

**Download an attachment**

Streams the raw bytes of a ticket attachment. Auth is required (API token or session cookie). Access check: ADMIN bypass; otherwise the caller must be a project member of the attachment's ticket's project — unknown or inaccessible attachments return 404 (minimal disclosure). Supports RFC 7233 single-range requests (Range: bytes=0-1023 → 206 Partial Content). Never exposes storage bucket keys or paths in response headers.

Parameters:
- `id` (path) string **required** — Attachment ID
- `Range` (header) string — Optional RFC 7233 byte range (e.g. bytes=0-1023). Omit for full file.

Responses:
- 200 Successful response (application/octet-stream)
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
