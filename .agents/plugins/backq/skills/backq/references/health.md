# Health

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Infrastructure health check endpoints. No authentication required.

## GET /api/health _(no auth)_

**System health check**

Returns the overall system health including database and storage backend status.

Responses:
- 200 Successful response `{ status: string, timestamp: string, database: string, storage: string, config: { storageBackend: string } }`

## GET /api/health/storage _(no auth)_

**Storage health check**

Returns detailed storage backend health including S3 or local filesystem status.

Responses:
- 200 Successful response `{ success: boolean, data: { status: string, backend: string, timestamp: string, checks: {…}, config: {…} } }`
- 400 Bad request `{ success: boolean, data: { status: string, backend: string, timestamp: string, checks: {…} } }`

## GET /api/health/ai _(no auth)_

**AI service health check**

Returns the health status of the AI integration (Anthropic Claude API connectivity).

Responses:
- 200 Successful response `{ status: string, timestamp: string, checks: { claudeAPI: {…}, database: {…}, recentProcessing: {…} }, configuration: { claudeModel: string, debugMode: boolean }, responseTimeMs: integer }`
- 400 Bad request `{ status: string, timestamp: string, error: string, message: string, responseTimeMs: integer }`
