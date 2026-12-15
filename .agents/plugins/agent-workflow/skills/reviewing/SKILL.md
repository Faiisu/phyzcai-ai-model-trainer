---
name: reviewing
description: "How to review a diff: rules and order checked apart, findings as must fix and should fix. Use when reviewing a diff, a branch or a commit."
---

# Reviewing

## Steps

1. Read the diff, and the code around it as far as needed. Judge from the code, the rules and the order, not from what somebody says about them. Read rule files of the base branch with `git show <base>:<file>`; do not merge.
2. **Rules:** does the change follow the rules of the repo (`AGENTS.md`, `CODING_STANDARDS.md`, the skills the brief names) and the contracts? Read each file of the diff against them. A sentence that holds a rule the user approved is compared with the base branch word for word; a reworded rule is a finding.
   A diff that changes a layout, a format or a multi-step change, or reads input from outside, is also read against the sections of [`implementing-backend`](../implementing-backend/SKILL.md#when-a-layout-or-a-format-changes) for them (readers listed, older state, undo, parsing, sweeper); a missing one is a finding.
3. **Order:** does the change do what the user ordered (the order is in the brief)? A part that is missing, extra or misread is a finding, and so is code that does not work. If the brief has no order, report this part as not checked.
4. Sort the findings of each check into **must fix** and **should fix**. A fix is described in the finding; the writer makes it.

## Done when

- Each file in the diff was read against the rules, or is named as not read.
- Each part of the order has its place in the diff, or is a finding.
- Each change in the diff belongs to a part of the order or to a rule that asks for it, or is a finding.
