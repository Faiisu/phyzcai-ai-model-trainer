# {{PROJECT_NAME}}

@AGENTS.md

The orchestrator (the session that talks to the user) invokes the skill `agent-workflow:orchestrating` before starting work, and reads the files listed in [`.agent-workflow/required-reading.txt`](.agent-workflow/required-reading.txt). A subagent reads these and other documents only when its brief names them. Where every document lives: [`CONTRIBUTING.md`](CONTRIBUTING.md#where-documents-live).

- The system is developed and run on {{MACHINE}}. `{{BASE_BRANCH}}` is the working branch; merging and pushing: the skill `orchestrating`, "Merge and push".
- The user writes in {{USER_LANGUAGE}}: reply to the user in {{USER_LANGUAGE}}. (Everything written into the repo stays in English, per `AGENTS.md`.)
