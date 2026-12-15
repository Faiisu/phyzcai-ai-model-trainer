---
name: implementing-backend
description: "How to write backend code (servers, libraries, services, deploy scripts): API first, errors fixed in the main system, safe changes of layouts and state. Use when writing or fixing backend, service, library or deployment-script code."
---

# Implementing the backend

## Steps

1. Read the order and, if there is one, the ADR or design document it follows.
2. Make the API first: each operation that is new or changed goes into its documented contract (the project's contract folders) before or with the code. Rules for what the backend owns: [`backend-owns-logic`](../backend-owns-logic/SKILL.md).
3. Write the code and new tests. A failing existing test means the system is fixed, not the test ("Do not change tests without asking the user" in `AGENTS.md`).
4. Call each new or changed API operation without a page, by a test or a script.
5. Run the checks for the changed parts ("Checks before saying done" in `CONTRIBUTING.md`).
6. Correct the documents that describe the change ([`writing-docs`](../writing-docs/SKILL.md)).
7. Write down what a page needs after the change, for the frontend role.

## Fix errors in the main system, not case by case

Never patch code just to get past one case met in the field (one site, device, service, time or input). For every error:
1. Find the cause.
2. Plan a change to the system's design, so that the main system (contract, shared library, core flow) handles this kind of case everywhere it can occur.
3. Change the main system according to that plan, with a test that reproduces the case.

If the main system cannot cover the case, do not add the special case on your own. Report why, with the options, and let the user decide. Restoring a live system during an outage (restart, rollback) is not a code change and stays allowed; the fix afterwards follows this rule.

## Dependencies

Check the licence of every new dependency, model or dataset against the policy in `CONTRIBUTING.md` ("Licences") before proposing it.

## When a layout or a format changes

A layout (deploy checkouts, unit files, folder structure) or a stored format (install files, state files) has readers beyond the code you change.
- **List the readers.** `git grep` for every tool, check, runbook step and precondition that reads it, and run each read-only against the live layout before relying on it. Why: code that passes its own tests can still break a health check or a deploy tool that reads the old layout. Check: each reader has a result, or is named in the report as not tried.
- **State of an older version is opaque.** An install or deploy tool moves from, and back to, the version before the change: it saves what it cannot read, and undo puts it back. Why: a new tool that refuses the old state and an old tool that refuses the new state leave the rollback with no working tool. Check: a test with the older layout for deploy and for undo.
- **A pre-check never blocks the way back.** A check that judges another component warns and goes on; only a check of the thing itself refuses. Why: a stopped peer that makes deploy and start refuse means a full stop cannot be undone. Check: start the thing with its peer stopped.
- **A child process that calls `systemctl --user` gets `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS`.** Why: without them it prints `Failed to connect to bus`. Check: run the tool from `env -i`.

## Apply and undo

A change that has several steps (swap a model, restart a capture, write a file) records the real state before each step and undoes by comparing that state with the current one, never by a flag set after the step (`swapped = True` after a swap that fails midway). Each undo step has its own guard, logs, and lets the others run. The answer says only what is true ("nothing was changed" only when everything is back), and the old error and old values come back too. A write that must land is flushed (`fsync`) before the file is named done; a failed flush is a failure. Check: a test that fails each step in turn and one undo step, and asserts the state and the answer.

## Input from outside

Parse with a full match on ASCII classes (`[0-9]`, not `\d` and not `str.isdigit()`) and a length cap before converting to a number. Why: `isdigit()` takes non-ASCII digits, `$` takes a trailing newline, and Python's `int()` of more than 4300 digits raises. Invalid client input is a 4xx, never a generic 500. In OpenAPI, `pattern` is ECMA-262 (no `\Z`, no `\A`) and every string has `minLength` and `maxLength`. Check: a test with `"１２"`, `"12\n"` and 5000 digits.

## A writer and a sweeper

Whatever deletes files (a retention sweep) and whatever rewrites them (metadata, delivery records) share one lock, and the writer first checks that the main file still exists. Why: a record written after the sweep removed its file is an orphan. Check: a test in which the sweep runs between the file and its write.

## A test server that reads a body

A `ConnectionError` while it reads the body counts as a cut request, not a failure of the server. Why: with TLS 1.3 session tickets a write can fail with `EPIPE` once the caller has closed, and the test flakes in CI.
