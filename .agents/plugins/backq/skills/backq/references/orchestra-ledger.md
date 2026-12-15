# Orchestra Ledger

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

The Orchestra task ledger hosted by BackQ, in its own database. Ledger calls use a ledger client token (`oql_…`, one project, one client), never a BackQ token, and send `X-Orchestra-Version`. Admin calls use a BackQ session or `bq_` user token of a system admin, or of an owner or admin of the workspace that owns the linked BackQ project. Every answer is `{ success: true, data }` or `{ success: false, error: <code>, message, details? }` with codes validation_error 400, unauthorized 401, forbidden 403, not_found 404, payload_too_large 413, client_too_old 426, rate_limited 429, internal_error 500, unavailable 503. Until the relay exists, a ledger call carrying X-Orchestra-Relayed-For is 403 and writes nothing.

## POST /api/orchestra/v1/projects

**Create a ledger project (admin)**

Creates a ledger project at changeNo 1 and writes a PROJECT_CREATE admin event and a BackQ AdminAuditLog row. With backqProjectId, an owner or admin of the workspace that owns that BackQ project may create it; without one, only a system admin. Answers 201. A key that already exists is 400. Not allowed while impersonating (403). Rate limit: 30 admin calls a minute per user. A failed audit-log write still answers 201 with a fixed text in warnings.

Body (`application/json`):
- `key` string **required** — Project key: letters, digits, ".", "_" or "-", 1–64 characters, starting with a letter or digit
- `name` string **required** — Display name, 1–200 characters
- `repoUrl` string **required** — Repository URL (required, may be null)
- `backqProjectId` string — The BackQ project this ledger is linked to (decides who besides a system admin may administer it)

Responses:
- 201 Successful response `{ success: boolean, data: { project: {…}, warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## PUT /api/orchestra/v1/projects/{key}/settings

**Set the writer-version floor and row creation (admin)**

Sets minWriterVersion (a strict x.y.z: ledger calls below it answer 426) and rowCreation (any: every client may create rows; permitted: only clients with mayCreateRows). Takes a new changeNo and writes a SETTINGS_UPDATE admin event with before and after. An unknown key is 404 for a system admin and 403 for anyone else.

Parameters:
- `key` (path) string **required** — Ledger project key

Body (`application/json`):
- `minWriterVersion` string **required** — Lowest Orchestra version allowed to call, x.y.z
- `rowCreation` string enum(any|permitted) **required** — Who may create rows

Responses:
- 200 Successful response `{ success: boolean, data: { project: {…}, warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/orchestra/v1/projects/{key}/clients

**List ledger clients (admin)**

Lists the project's clients, oldest first. Never shows a token or its hash, only the 12-character token prefix. A read: writes no event and no audit row.

Parameters:
- `key` (path) string **required** — Ledger project key

Responses:
- 200 Successful response `{ success: boolean, data: { clients: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## POST /api/orchestra/v1/projects/{key}/clients

**Mint a ledger client token (admin)**

Creates a client and returns its token ONCE (oql_ + 32 random bytes; only its SHA-256 hash is stored). Answers 201 with Cache-Control: no-store. Writes a CLIENT_MINT admin event (never the token) and an audit row. mayRelay: true is refused (400) because the relay is not built yet; mayRelay is always false.

Parameters:
- `key` (path) string **required** — Ledger project key

Body (`application/json`):
- `name` string **required** — Client name, 1–200 characters
- `lane` string — A label for the lane this machine usually runs (never checked against an operation's lane)
- `host` string — Host label
- `mayCreateRows` string — May create rows when the project's rowCreation is permitted (default false)
- `mayRecordLandings` string — May record a landing on a row another lane holds (default false)
- `mayRelay` string — Only false is accepted until the relay exists

Responses:
- 201 Successful response `{ success: boolean, data: { client: {…}, token: string, warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## PUT /api/orchestra/v1/projects/{key}/clients/{id}

**Change a client's permissions (admin)**

Changes mayCreateRows and/or mayRecordLandings (at least one). A revoked client cannot be changed: 404 and nothing written. Writes a CLIENT_UPDATE admin event with before and after.

Parameters:
- `key` (path) string **required** — Ledger project key
- `id` (path) string **required** — Client id (a UUID, from the mint answer)

Body (`application/json`):
- `mayCreateRows` string — May create rows
- `mayRecordLandings` string — May record landings on rows another lane holds
- `mayRelay` string — Only false is accepted until the relay exists

Responses:
- 200 Successful response `{ success: boolean, data: { client: {…}, warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## DELETE /api/orchestra/v1/projects/{key}/clients/{id}

**Revoke a client (admin)**

Revokes the client: its token answers 401 from then on. Writes a CLIENT_REVOKE admin event. Revoking an already revoked client answers its record and writes nothing.

Parameters:
- `key` (path) string **required** — Ledger project key
- `id` (path) string **required** — Client id

Responses:
- 200 Successful response `{ success: boolean, data: { client: {…}, warnings: [object] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/orchestra/v1/projects/{key}/state

**Project state and the caller's own permissions**

The project's settings, change counter and counts, and what the calling token may do, so a verb that creates rows can refuse before any work. client.mayRelay is always false and relayedFor always null until the relay exists. A token for another project gets 403, whether or not the key exists.

Parameters:
- `key` (path) string **required** — Ledger project key (must be the token's project)
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z; below the project floor the answer is 426

Responses:
- 200 Successful response `{ success: boolean, data: { project: {…}, client: {…}, relayedFor: string nullable, changeNo: integer, minWriterVersion: string, serverTime: string, recommendedFreshnessSeconds: integer, counts: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string, details: { minWriterVersion: string } }`

## GET /api/orchestra/v1/projects/{key}/changes

**Pull everything accepted after a change number**

Everything accepted after since, oldest first, from rows, events (admin events included), claims, landings and the envelope; a row, claim, landing and the envelope appear once at their latest change. A page stops at limit changes or about 8 MB of row bodies and always holds at least one change; repeat with since = nextSince while more is true. A heartbeat is not a change. A row body is returned as a JSON string, byte for byte.

Parameters:
- `key` (path) string **required** — Ledger project key
- `since` (query) integer — A changeNo; 0 when omitted
- `limit` (query) integer — 1–1000, default 500
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z

Responses:
- 200 Successful response `{ success: boolean, data: { rows: [{…}], events: [{…}], claims: [{…}], landings: [{…}], envelope: string nullable, nextSince: integer, more: boolean } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## POST /api/orchestra/v1/projects/{key}/sync

**Write a batch of operations**

One call carries 1–500 operations (at most 5 MB, counted while reading), applied in order in one transaction under the project lock: row.put (compare-and-swap on baseRev; null creates; the id must match ^[a-zA-Z][a-zA-Z0-9]*-(\d+|[0-9a-hjkmnp-tv-z]{16})$ or it is refused invalid_row_id; a change of the stored lane under a live claim, to other than the claim's lane or to none, is refused claimed_by_other), row.delete (leaves a tombstone), event.append, claim.acquire, claim.heartbeat, claim.release, landing.record, envelope.put. atomic (default true): if any result is not ok, nothing is written and a would-be ok carries rev: null and changeNo: null. Each opId (a version 4 or 7 UUID; any other, version 8 included, is 400) that wrote is remembered 30 days and a replay returns the stored result; a conflict or refusal is not remembered, nor a heartbeat. A body is a JSON object sent as a string, at most 256 KB (413), stored and returned byte for byte. Results: ok (rev, changeNo, warnings, expiredFrom on a takeover), conflict (the server's rev and body), refused (reason not_permitted, unknown_row, claimed_by_other, not_held or invalid_row_id; heldBy with claimed_by_other).

Parameters:
- `key` (path) string **required** — Ledger project key
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z; recorded on the events written

Body (`application/json`):
- `atomic` string — All or nothing (default true); false only for an outbox replay of independent operations
- `ops` string **required** — Operations, each with op and a client-made opId; see the description for the eight kinds and their fields

Responses:
- 201 Successful response `{ success: boolean, data: { results: [{…}], changeNo: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/orchestra/v1/projects/{key}/rows

**Query rows**

Rows by id, leaving out archived and deleted rows unless asked. Pages by limit and an opaque cursor (repeat with cursor = nextCursor while more is true), also stopping at about 8 MB of bodies. fields=a,b returns fields: {…} (from the parsed copy, for looking, never for writing back) in place of body. asOf answers from row history and combines only with archived, deleted, limit and cursor; with fields or a column filter (status, lane, module, card, file, changedSince) it is 400. A parameter given twice is 400.

Parameters:
- `key` (path) string **required** — Ledger project key
- `status` (query) string — Exact status
- `lane` (query) string — Exact lane
- `module` (query) string — Exact module
- `card` (query) string — Card key (from a card: tag)
- `file` (query) string — A path the row lists in files, sharedFiles or expectedScopePaths
- `changedSince` (query) integer — Rows whose changeNo is above this
- `archived` (query) string — exclude (default), include or only
- `deleted` (query) string — exclude (default) or include
- `asOf` (query) string — An ISO 8601 time with Z or an offset: each row as it was then
- `fields` (query) string — A comma list of up to 100 body fields
- `limit` (query) integer — 1–1000, default 500
- `cursor` (query) string — nextCursor of the page before
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z

Responses:
- 200 Successful response `{ success: boolean, data: { rows: [{…}], nextCursor: string nullable, more: boolean } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/orchestra/v1/projects/{key}/rows/{id}

**Read one row**

One row record. An archived row is answered (archived: true). A deleted or unknown row is 404, unless deleted=include, which answers the tombstone. Knows only the deleted and fields parameters.

Parameters:
- `key` (path) string **required** — Ledger project key
- `id` (path) string **required** — Row id (URL-encoded)
- `deleted` (query) string — exclude (default) or include
- `fields` (query) string — A comma list of up to 100 body fields
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z

Responses:
- 200 Successful response `{ success: boolean, data: { id: string, rev: integer, changeNo: integer, archived: boolean, deleted: boolean, body: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/orchestra/v1/projects/{key}/rows/{id}/history

**A row's versions**

A row's versions after since (a rev), oldest first, a deletion included. Pages like /events (repeat with since = nextSince while more). An unknown row is 404; a page past the end is empty. relayedFor is always null until the relay exists.

Parameters:
- `key` (path) string **required** — Ledger project key
- `id` (path) string **required** — Row id
- `since` (query) integer — A rev; 0 when omitted
- `limit` (query) integer — 1–1000, default 500
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z

Responses:
- 200 Successful response `{ success: boolean, data: { history: [{…}], nextSince: integer, more: boolean } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/orchestra/v1/projects/{key}/snapshot

**The whole ledger at one change number (streamed)**

The whole ledger at one consistent changeNo from one read-only transaction, streamed, gzip-compressed when Accept-Encoding allows it (Vary: Accept-Encoding, Cache-Control: no-store). Deleted rows and their landings are left out; claims holds unreleased claims with their current expiresAt; events are paged from /events. At most 2 snapshots stream per app instance: one more is 503 with Retry-After: 5. A caller that takes nothing for 30 s is cut off; retry from the start. Knows no query parameter.

Parameters:
- `key` (path) string **required** — Ledger project key
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z
- `Accept-Encoding` (header) string — gzip to receive a compressed stream

Responses:
- 200 Successful response `{ success: boolean, data: { changeNo: integer, envelope: {…}, claims: [{…}], landings: [{…}], rows: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/orchestra/v1/projects/{key}/events

**The decision journal**

Events after since (a changeNo), oldest first, in the shape changes gives an event; filters compare exactly. Repeat with since = nextSince while more is true. Events are append-only: no call edits or deletes one.

Parameters:
- `key` (path) string **required** — Ledger project key
- `row` (query) string — Row id
- `kind` (query) string — Event kind
- `category` (query) string — Event category
- `since` (query) integer — A changeNo; 0 when omitted
- `limit` (query) integer — 1–1000, default 500
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z

Responses:
- 200 Successful response `{ success: boolean, data: { events: [{…}], nextSince: integer, more: boolean } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/orchestra/v1/projects/{key}/impact

**Cross-lane impact of paths or a row**

Exactly one of paths (comma list, at most 100) or row. For each path, the rows naming it (how: files, sharedFiles or expectedScope); the rows that depend on the matched rows, to depth (1–10, default 1); the 50 most recent events of the matched rows, newest first. In-progress rows (status in-progress, or a live claim) come first. dependents and each path's rows hold at most 2,000 entries and truncated says when anything was cut. row= never lists the row itself and is 404 for an unknown or deleted row. Deleted rows never appear; archived rows only with archived=include or only.

Parameters:
- `key` (path) string **required** — Ledger project key
- `paths` (query) string — A comma list of file paths
- `row` (query) string — A row id
- `depth` (query) integer — 1–10, default 1
- `archived` (query) string — exclude (default), include or only
- `X-Orchestra-Version` (header) string **required** — The calling Orchestra version, x.y.z

Responses:
- 200 Successful response `{ success: boolean, data: { truncated: boolean, changeNo: integer, generatedAt: string, paths: [{…}], dependents: [{…}], decisions: [{…}] } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ success: boolean, error: string, message: string }`

## GET /api/health/orchestra _(no auth)_

**Ledger database health check**

Health of the Orchestra ledger database, separate from /api/health so a ledger outage never fails the load balancer's check. 200 when connected and migrated (names the latest applied migration); 503 when not migrated, unreachable (database: disconnected) or not configured (database: not_configured). No authentication.

Responses:
- 200 Successful response `{ status: string, timestamp: string, database: string, migration: string }`
- 400 Bad request `{ status: string, timestamp: string, database: string }`
