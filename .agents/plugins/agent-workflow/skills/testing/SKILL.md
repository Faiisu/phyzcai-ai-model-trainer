---
name: testing
description: "How to test: which checks to run, real use in the test environment, new tests, and what the live system allows. Use when running tests, trying the system in real use, or writing new tests."
---

# Testing

## Steps

1. Note the commit under test. Do not merge, and add nothing to the branch while testing.
2. Run the tests for the changed parts ("Checks before saying done" in `CONTRIBUTING.md`), and every check the brief names.
3. Try the system in real use, in the test environment that `CONTRIBUTING.md` names ("Test environment"). The live system is only looked at. Anything that changes or restarts it, or loads its hardware, needs the user's order. A resource of the live system that allows one user only (a device session, a lock) is never taken: use the test environment.
4. Write new tests where the brief asks for them, and run each to its end.
5. Stop the browser, the test server and the test environment that you started, by the end of the test environment's runbook.

## Done when

- Each check that the brief or the list of checks names for the changed parts has one result: passed, failed or not run. Skipped counts as not run; it is [not a pass](../orchestrating/SKILL.md#merge-and-push).
- Each new test has run to its end, and its result is in the report.

## Live state seen from a sandbox

A sandbox can show a wrong live state (services inactive, processes missing), because it lacks the user's session. Before a report says what runs, the orchestrator reads it directly with the read-only command in `CONTRIBUTING.md` ("Live system"); the report says which of the two it states.
