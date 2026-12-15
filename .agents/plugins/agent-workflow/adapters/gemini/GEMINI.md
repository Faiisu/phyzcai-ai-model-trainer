# {{PROJECT_NAME}}

@./AGENTS.md

The orchestrator (the session that talks to the user) reads the skill `.gemini/skills/orchestrating/SKILL.md` before starting work, and reads the files below at the start of a session and again after a context summary. A subagent reads these and other documents only when its brief names them. Where every document lives: [`CONTRIBUTING.md`](CONTRIBUTING.md#where-documents-live).

Required reading:

{{REQUIRED_READING}}

- The system is developed and run on {{MACHINE}}. `{{BASE_BRANCH}}` is the working branch; merging and pushing: the skill `orchestrating`, "Merge and push".
- The user writes in {{USER_LANGUAGE}}: reply to the user in {{USER_LANGUAGE}}. (Everything written into the repo stays in English, per `AGENTS.md`.)
