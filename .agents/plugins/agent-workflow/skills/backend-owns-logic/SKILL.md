---
name: backend-owns-logic
description: "Backend decides all data and runs every flow; frontends only send controls and display. Use when designing, writing or reviewing an API, a page, or where a calculation, filter or flow step belongs."
---

# The backend owns data and logic

## Data is decided by the backend only

Every decision about **data** is made in a backend and sent to its frontend. The frontend only displays what it receives.

The backend decides:
- **What is included:** sources, filters (for example a minimum duration), which roles count, and which days are valid or excluded.
- **How it is calculated:** aggregates, averages, ratios, counts, groupings and time windows (hour, day, range boundaries).
- **When data is fresh:** update period, `updated_at`, `next_update_at`, and cache lifetime (`Cache-Control`, `ETag`). The frontend refetches when the backend says new data is due. It never hard-codes its own refresh interval.
- **Limits and thresholds:** for example the minimum stay for a trend, and the start date of valid data.

The frontend may only:
- Render, lay out and format values for display (number and date formatting, units, labels, colours, chart choice).
- Keep a client cache that obeys the lifetime the backend gives.
- Hold UI state: tabs, selected range, chart/table toggle, sidebar shown or hidden. The selected range is sent to the backend as a request; the backend decides what data that range covers.

When designing or changing a feature:
- If a number on screen needs a new calculation, filter or setting, add it to the backend API (and to the contract if it crosses a system boundary). Do not compute it in the frontend.
- If you find frontend code that still decides data, do not extend it. Note it as debt, and move it to the backend when that area is touched.
- In your report, say which side owns each new piece of data.

## Backend runs the system; frontend only sends controls and displays

Never design a frontend and a backend as a coupled pair that share the system's logic. Every algorithm and every flow of the system (calculations, decisions, state transitions, workflows, validation, retries, scheduling, ordering of steps) runs in the backend. The frontend only:
- **sends controls:** user intents as requests or commands (for example "apply this config", "restart", "select this range"), carrying no logic of its own about what happens next;
- **displays:** what the backend returns, in the form the backend's purpose calls for.

Consequences:
- The backend is complete without the frontend. Any flow can be driven through its API (by a script, a test or another client) and gives the same result. The frontend can be replaced without changing system behaviour.
- The frontend never chains backend calls to implement a flow, never decides the next step, and never re-checks or recomputes what the backend decided. If a screen needs a multi-step flow, the backend exposes it as one operation (or as a state machine it owns) and reports progress.
- Design and review the backend API first, from the system's purpose; then design the frontend as a client of it. In your report, name the backend operation behind every control on the screen.
