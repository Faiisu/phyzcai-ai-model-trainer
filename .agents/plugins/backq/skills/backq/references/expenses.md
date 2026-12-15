# Expenses

Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.

Submit, manage, and approve expense reports with multi-currency support and file attachments.

## GET /api/expenses

**List expenses**

Returns expense records for the authenticated user. Managers can see their team's expenses.

Parameters:
- `status` (query) string — Filter by status: DRAFT, SUBMITTED, APPROVED, REJECTED
- `dateFrom` (query) string — Start date filter
- `dateTo` (query) string — End date filter

Responses:
- 200 Successful response `{ success: boolean, data: { expenses: [{…}], pagination: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## POST /api/expenses

**Create an expense**

Creates a new expense record.

Body (`application/json`):
- `date` string **required** — Expense date (ISO 8601)
- `amount` number **required** — Amount
- `currency` string **required** — Currency code (e.g. USD, THB)
- `description` string **required** — Expense description
- `categoryId` string — Expense category ID
- `projectId` string — Associated project ID

Responses:
- 201 Successful response `{ success: boolean, data: { id: string, date: string, amount: integer, currency: string, description: string, status: string, userId: string, createdAt: string } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/expenses/approval

**List pending expense approvals**

Returns expenses pending approval. Accessible to managers and admins.

Responses:
- 200 Successful response `{ success: boolean, data: { view: string, level: integer, users: [{…}], totalUsers: integer, totalAmount: integer } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`

## GET /api/expenses/reports

**Get expense reports**

Returns aggregated expense data for a date range.

Parameters:
- `dateFrom` (query) string **required** — Start date
- `dateTo` (query) string **required** — End date

Responses:
- 200 Successful response `{ success: boolean, data: { totalAmount: integer, totalExpenses: integer, byCurrency: [{…}], byCategory: [object], filterOptions: {…} } }`
- 401 Unauthorized `{ success: boolean, error: string }`
- 400 Bad request `{ error: string }`
