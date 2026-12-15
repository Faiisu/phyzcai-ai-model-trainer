---
name: designing
description: "How to design big work: two or three options with one recommendation, separate backend and frontend layers, services that own their flow, and the ADR after the user's choice. Use when designing the structure of the system, a contract, or the split between backend and frontend."
---

# Designing

## Steps

1. Read the requirements and the documents of the parts the order touches.
2. Write two or three options. Each covers every part of the order, or names the part it leaves out. For each option: the contract it needs or changes, what the backend does, what the frontend does, pros and cons. Follow [`backend-owns-logic`](../backend-owns-logic/SKILL.md) (backend API first) and, for a system of services, [Services](#services).
3. Recommend one option, and end with the choice the user has to make, as one question.
4. After the user's choice: write the ADR or design document that states it ([`writing-docs`](../writing-docs/SKILL.md)), and name what the backend role has to write in the project's contract folders, if anything.

## Separate backend and frontend layers

Every design keeps the backend and the frontend as separate layers, with their own code, their own folder and build, and a documented contract between them (API spec or schema). The frontend never reaches past that contract into backend internals (files, databases, data planes between services), and the backend never assumes a particular frontend. This holds even when they ship together (for example a console embedded in a binary): they still live in separate folders and talk only through the contract.

## Technical function first

Design the technical function. Leave out decoration and optional display features (icons, showcase views); every extra has to be kept in the contract, the backend, the frontend and the tests. When a limit is found in an extra, propose removing it before extending it.

## Services

For a system made of services and a host (a control center, a console) that shows them:
- **Services own their flow and configuration.** Each service declares what it connects to and its own settings; a change is made at the service. The host only displays what the services declare; it never delivers, edits or rolls back their flow or configuration.
- **Services judge their own health.** Each service judges its own health and the links it opens; the host relays and shows that judgement with the time of the service's last report. A health check asks two things: is the service up, and is it connected to what it needs.
- **Services and the host are not coupled.** One branch, one test run and one deployment per service. Services may depend on each other where their design needs it.
- **Simple data path first.** The simplest data path is the default; an optimisation (zero-copy, references into shared memory) is proposed only when a measurement shows the need.
