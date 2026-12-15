---
name: implementing-frontend
description: "How to write web pages as a client of the backend API: one function per page, texts and data from the backend, wording that says what is measured. Use when writing or changing a page of a console or dashboard."
---

# Implementing the frontend

## Steps

1. Read the API the page uses. The page shows what the API returns; it holds no [system logic or data decisions](../backend-owns-logic/SKILL.md). What the API lacks goes into the report, for the backend role.
2. Render what the backend or the services declare; never hard-code it.
3. Write the code.
4. Open each changed page in a browser with a backend behind it (a test server is enough), and do the [design check](../frontend-design-check/SKILL.md) after the last edit.
5. Run the checks for the changed parts ("Checks before saying done" in `CONTRIBUTING.md`).
6. Stop the browser and the test server that you started ("Background commands end" in `AGENTS.md`).

## One function per page

- Each function gets its own page with its own URL; do not stack several lists or tools on one screen.
- Show no status indicator for the normal case (such as a green "live" badge): being able to open the page already shows that it works. Show one only when something is wrong.
- Content is balanced: it fills the area beside the navigation with equal left and right margins; check this in the screenshots.

## Wording says what is measured

Every figure is named for what the system measures, never for more than the measurement supports. Example: a detector that cannot tell people apart counts traffic (people in view), not customers. Explanations say what is measured and how.

## Texts: the backend owns them

A reason, state or label that the backend sends is shown as given; the page adds no prefix, suffix or rewording of it. Lists and short labels get their own short texts from the backend. Why: a page prefix on top of the backend's reason printed the same word twice. Check: open the page with each state and read that no word is repeated.
