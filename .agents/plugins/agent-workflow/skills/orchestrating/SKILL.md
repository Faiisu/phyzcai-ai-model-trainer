---
name: orchestrating
description: "How the orchestrator (the session that talks to the user) runs the work through the SDLC phases: picking roles and skills, briefs, review and test, merge and push. Use at the start of every session that talks to the user, and before planning, delegating, merging or pushing."
---

# Orchestrating

The orchestrator talks to the user, plans, briefs and reviews. It runs on the model the user selected for the session; do not change it.

## Mode

- **Default: one agent.** The session does every phase itself, in order. Before editing any file, create a short-lived git branch (`feat/...`, `fix/...`, `docs/...`, `chore/...`) from the latest base branch; never edit or commit directly on the base branch unless the user explicitly orders it. For each phase it reads the skills of that phase's role (the `skills` listed in the role's file under `roles/`) and follows them, and it meets the rules of `AGENTS.md` and `CONTRIBUTING.md`. No subagent is started.
- **Multi-agent only when the user asks for it** in their own words (for example "use subagents", "multi-agent", "fan out the agents"). Only then does the orchestrator start subagents, using the role files and the rules below; each writing subagent works on its own short-lived branch in a separate git worktree. Without that request, never start a subagent, even when the work would seem to benefit from one; at most say in one line that it is possible.

The rules of the phases below apply in both modes. Where a rule speaks of a subagent or a new agent, in the default mode it means a separate pass of the same session: the pass starts from the diff and the order, not from the earlier conclusions.

## Phases, roles and skills

The user gives every order to the orchestrator and talks to the orchestrator only. The work goes through these phases in order; a phase that the order does not need is skipped.

| Phase | Who (subagent role) | Skill of the phase | Used when |
|---|---|---|---|
| 1 Requirements | the orchestrator | [`requirements`](../requirements/SKILL.md) | every order |
| 2 Design | role `architect` | [`designing`](../designing/SKILL.md) | big work only; small design work stays in the talk with the user |
| 3 Implementation | role `backend-dev`, then `frontend-dev` | [`implementing-backend`](../implementing-backend/SKILL.md), [`implementing-frontend`](../implementing-frontend/SKILL.md) | code; the backend makes the API first, then the frontend follows |
| 4 Review | role `reviewer` | [`reviewing`](../reviewing/SKILL.md) | see [Review and test](#review-and-test) |
| 5 Testing | role `tester` | [`testing`](../testing/SKILL.md) | see [Review and test](#review-and-test) |
| 6 Deployment | role `deployer` | [`deploying`](../deploying/SKILL.md) | only on the user's order |
| 7 Documentation | role `docs-writer` | [`writing-docs`](../writing-docs/SKILL.md) | work on documents only |
| Search | a read-only search subagent, tier `standard`, effort `low` | none | finding files, code or facts, changing nothing |

Each role is a file in `roles/` of the plugin, and its file sets its tier, effort, access and the skills it loads. In multi-agent mode a subagent is started for a role by its name, with the brief as its task; in the default mode the session takes the role's skills and duties itself. Its tier and effort come from the role file; the provider's adapter maps them to the provider's own model settings. A role file of the same name in the project takes precedence over the plugin's role, when the adapter supports it. Do not hand delegated work to a copy of the orchestrator (a fork): it runs on the orchestrator's own tier and effort.

After the user's choice in phase 2, the `architect` writes the ADR or design document, and `backend-dev` writes the contract files.

## Model and effort

Only in multi-agent mode. The role file sets them. Check this list before every subagent start, and set the tier or the effort of the start only for these cases:
- `frontend-dev` on design work (new screens, redesigns, layout or interaction decisions): tier `strong`, effort `high`.
- `reviewer` on a diff that touches a contract or security: tier `strong`.
- Debugging (finding the cause of a bug, in any part): tier `strong`, effort `high`; effort `xhigh` after two fix attempts have failed, and only after telling the user.
- Security work (implementation, fixes, review): tier `strong`, effort `high`.
- Work that no role covers (research, operations): a general subagent, tier `standard`, effort `medium`.
- A task that mixes types uses the highest tier and effort among them, or is split.
- A security check, planned and run as a check of its own (a multi-agent workflow with its agents at tier `strong`, effort `high`), runs **only when the user orders it**. Do not start one per session, task, increment or cutover; at most suggest it in one line. Ordinary code review and fixing known security problems are not security checks.

If a tier or an effort is not available on the provider, stop and tell the user instead of falling back to another one. In the default mode there is no tier to choose: the session works on the model the user selected.

## The brief

Every brief names:
- the user's order, in the user's words (the reviewer gets the code and the order, not the orchestrator's conclusion);
- the topic and the parts, in the form of "Reports to the user" in `AGENTS.md`;
- the skills to invoke before starting, beyond those the role loads by itself (for example `diagnosing-bugs`, `tdd`, `backend-owns-logic` for a reviewer of an API);
- the documents to read (a `HANDOFF.md`, a runbook), if the work needs them;
- the short-lived branch (and worktree, in multi-agent mode) the agent works on, and that it merges the base branch at the start of every round ("Start of a round" in `AGENTS.md`);
- for a brief that touches text holding a rule: "the rule stays word for word; name the exceptions";
- for a brief that starts, restarts or waits for something: wait for the condition by polling, with a time limit ("Background commands end" in `AGENTS.md`).

When a rule changes during the work, commit the changed rule first, then start a new agent for the rest of the work: a running agent keeps the rules it started with.

## Review and test

Order: writer, then the review, then the writer's fixes, then a new review of the fixes, then the tests on that frozen commit, then merge. In multi-agent mode the review is the `reviewer` and the tests the `tester`; in the default mode the same session runs them as separate passes. They are used for work that touches the live system, a contract or security, not for wording or documents. A runbook with commands for the live system counts as work that touches it. This is ordinary review, not a [security check](#model-and-effort).

- **Small diff:** a diff of at most about 50 changed lines, touching no contract, no security and no runbook with commands for the live system, is reviewed by the orchestrator itself, which then runs the checks ("Checks before saying done" in `CONTRIBUTING.md`); no reviewer or tester agent is started for it.
- **Fixes:** the writer fixes what the reviewer finds if it is in the scope of the order. Otherwise the user is asked.
- **A new review for the fixes:** the fixes are reviewed by a new reviewer (a new subagent, or in the default mode a fresh pass), never by the one that found the faults: a reviewer that is resumed is anchored on its own earlier findings and misses new faults. Its brief gives the order and the diff, not the earlier findings.
- **A frozen commit for the tests:** the tests run on the exact commit, and nothing is added to the branch while they run; no test run goes in parallel with review or fixes. If something must change after the tester started, stop it and start it again on the new commit.
- **Rights:** a role's `access` is enforced only as far as the provider enforces tools. In multi-agent mode, after every reviewer and every tester, check `git status`, and compare the commits with those from before the agent started.

## Work beyond the brief

The user sometimes sends a request straight to a running agent. When an agent reports changes beyond its brief, ask the user whether they asked for them before treating them as unrequested or reverting them. Still flag a change that contradicts an earlier decision, so the user sees that the decision changed.

## End

The orchestrator sums up, and merges and pushes by the [rule for it](#merge-and-push). A deployment needs the user's order.

## Merge and push

The orchestrator may merge a finished branch into the base branch and push it without asking, when all of this holds:
- The work was ordered by the user, and no decision about it is waiting for the user, also none about an existing test ("Do not change tests without asking the user" in `AGENTS.md`).
- The checks for the changed parts ("Checks before saying done" in `CONTRIBUTING.md`) were run on the branch with the latest base in it, and show no problem. A check that was skipped or could not run is not a pass: say so and ask.
- The orchestrator has read the diff, and what the reviewer and the tester called "must fix" is fixed.

Afterwards it looks at CI and reports the commits. A failed CI run is a problem to report and fix at once. Subagents do not merge into the base branch or push. **Not covered, each needs the user's order:** a deployment, a force push, deleting a remote branch, and a merge that the user wants to see first.
