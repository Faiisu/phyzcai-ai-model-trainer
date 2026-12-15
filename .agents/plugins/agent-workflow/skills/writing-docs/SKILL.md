---
name: writing-docs
description: "Rules for every repo document (single source of truth, where each kind lives, the present only, the check on each edit). Use before writing or editing any document, ADR, runbook, HANDOFF or README, and after any change of the system that a document describes."
---

# Writing documents

## Single source of truth (SSOT)

Every fact, rule, decision, contract, schema, number or procedure is written in exactly **one** place. Every other document that needs it links to that place; it does not copy, restate or summarise it in a way that could drift. Owners by kind:
- Decisions and their reasons: one ADR in the owning `adr/` folder. A later ADR supersedes an earlier one explicitly; it does not silently restate it. Each ADR folder has an index (links only).
- Contracts and schemas: the project's contract folders only. Code, tests and docs reference or load those files; no copies.
- Procedures: one runbook in the owning `runbooks/` folder.
- Current status and open work: one `HANDOFF.md` per system (it links to the system docs instead of restating them).
- Design and architecture: one document per subject in the owning `architecture/` folder.
- Agent rules: `AGENTS.md` for the rules of every agent, the role files for a role, the skills for how a step of the work is done. the entry file of each provider only points to them.
- Measured numbers belong in the document of the change that measured them. Elsewhere, link to them instead of repeating them.

Where each kind lives in this project: `CONTRIBUTING.md`, "Where documents live". The owner rule: the part that owns the code owns the document; if no single part owns it, it goes to `CONTRIBUTING.md`. Component READMEs cover only build, run and test, and link to the design docs instead of restating them.

## The present only

A document, a comment and a test say what is, not what was: no "as before", "since", "no longer", "in commit X we", no dated notes about what changed, no history sections. Delete text about what is gone; git keeps the past. Why: history text makes agents act on states that no longer exist. An ADR still records who decided what, and when. Check: `git grep -n -i -E "as before|used to|no longer|previously"` on the touched files.

## A rule stays word for word

A sentence that holds a rule the user approved is never reworded to fit the code or the document around it. When the system does not follow the rule, keep it word for word and name the places that break it, in the present tense, or fix the system.

## Check on every edit of a document

Do this before committing, and say in your report that you did:
1. Search the repo for other places that state the same fact (`git grep` on the key terms, numbers, file names). If you find a copy, keep the owner, replace the copy with a link, or delete it.
2. If you changed a fact, update or remove every place that linked to or depended on the old wording.
3. If no single owner exists yet, create it in the right place, then link to it.
4. Run the documentation check that `CONTRIBUTING.md` names ("Checks before saying done"). Check by hand what it does not cover.
5. For a document that states the present state of the system (a `HANDOFF.md`, a runbook, an architecture document, a component README), check the **content** against the system; a link checker says nothing about whether a document is true. Compare what the document says as the present (names, paths, ports, commands and options, numbers, states such as "running" or "planned", what exists) with the code, the tools, the settings and, read-only, the running system. Say in your report what you compared it with, and what you could not check.

## After every change of the system

After every change of the system (code, contract, settings, deployment, removal), in the same piece of work, search for the documents that describe what changed, and correct them. A change is not done while a document still states the old state as the present.

## Tools named in a document

A runbook or ADR step that names a tool is run read-only (or `--help`) against the live system when the document is written or touched; a tool that does not work with the live layout is a finding for the report, not a step to keep.
