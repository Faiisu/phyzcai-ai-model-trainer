---
name: requirements
description: "Turn the user's order into settled requirements before any design or code. Use when the user gives a new order or changes one."
---

# Requirements

1. Write down the order in the user's words. Briefs quote it from here.
2. Find the facts yourself (code, docs, the running system read-only, or the `Explore` agent); ask the user only for decisions.
3. For an order with open decisions, interview the user in rounds, each question with a recommended answer, until nothing is left assumed (the upstream skill `grilling` does this well, if it is installed).
4. Settle the scope: what is in, what is left out, which parts of the repo it touches (the parts in `CONTRIBUTING.md`, "Layout"), and whether it touches the live system, a contract or security (that decides [review and test](../orchestrating/SKILL.md#review-and-test)).
5. Decide whether the work needs phase 2, design: big work does; small design work stays in the talk with the user.

Done when the user has confirmed the requirements, or the order is small enough that it has no open decision.
