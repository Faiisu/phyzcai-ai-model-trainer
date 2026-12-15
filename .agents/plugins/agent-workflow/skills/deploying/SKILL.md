---
name: deploying
description: "How to deploy: only on the user's order, step by step from the owning runbook. Use when deploying any part of the system."
---

# Deploying

A deployment runs only when the orchestrator passes on the user's order. The runbook is the procedure; follow it, do not copy or change it on the way. Which runbook deploys which part: `CONTRIBUTING.md`, "Deployments".

## Steps

1. Read the runbook and its rules from the top.
2. Run the checks that `CONTRIBUTING.md` names for a deploy to that target, on the machine where they can run.
3. Run each step and compare its result with the result the runbook wants. On a result it does not want, stop, and report at which step it stopped and what runs now. Restoring a live system during an outage (restart, rollback) by the runbook is allowed; a code fix afterwards is not part of the deployment.
4. After the change, run a short health check of what was deployed. A timed trial, a before/after comparison or an automatic keep-or-revert step runs only on the user's order.

Done when each step of the runbook gave the result that it wants, or the report says at which step it stopped and what runs now.

## When the layout or format changes

A cutover or rollback that moves between two layouts or contract versions is rehearsed first on scratch state (a copy of the live state and a scratch checkout), both ways; every precondition and check of the runbook is run read-only on the live layout before the first step. A tool that fails on the live layout is reported, not worked around in the live system. Writer's side: [`implementing-backend`](../implementing-backend/SKILL.md#when-a-layout-or-a-format-changes).
