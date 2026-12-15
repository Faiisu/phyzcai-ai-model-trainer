#!/usr/bin/env bash
# Install the Gemini CLI command /agent-workflow:setup on this machine.
# Usage: bash <plugin_root>/adapters/gemini/install-command.sh
# Writes ~/.gemini/commands/agent-workflow/setup.toml with this checkout's absolute path filled in.
set -euo pipefail

plugin_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
target_dir="${HOME}/.gemini/commands/agent-workflow"
target="${target_dir}/setup.toml"
mkdir -p "$target_dir"

cat >"$target" <<'TOML'
description = "Set up agent-workflow in the current project (Gemini CLI)"
prompt = """
You are setting up the agent-workflow rules in the project in the current working directory. The plugin checkout is ROOT_PATH_HERE. Wherever the skill text below names the plugin root by its variable, read the same path.

1. Run this in the shell and report its output: python3 ROOT_PATH_HERE/adapters/gemini/sync.py "$PWD"
   It writes .gemini/skills/ and .gemini/agents/ from the plugin's skills/ and roles/. Do not edit those files by hand.
2. Then do the steps of ROOT_PATH_HERE/skills/setup/SKILL.md, with these differences for Gemini CLI:
   - Write GEMINI.md from ROOT_PATH_HERE/adapters/gemini/GEMINI.md, and fill it the same way. It loads AGENTS.md with @./AGENTS.md.
   - Do not write CLAUDE.md. The list in .agent-workflow/required-reading.txt is the one the template calls REQUIRED_READING: put its entries into GEMINI.md under "Required reading".
   - Write AGENTS.md, CODING_STANDARDS.md and CONTRIBUTING.md as the skill says. Never overwrite an existing file.
   - In the check of step 5, grep GEMINI.md instead of the entry file of Claude Code.
3. Report each file as written, merged or left as it was, and the output of step 1.
"""
TOML

# Put the real checkout path in place of the placeholder (the path has no "|").
sed -i '' "s|ROOT_PATH_HERE|${plugin_root}|g" "$target" 2>/dev/null || sed -i "s|ROOT_PATH_HERE|${plugin_root}|g" "$target"

backq_dir="${HOME}/.gemini/commands/backq"
mkdir -p "$backq_dir"
cat >"$backq_dir/setup.toml" <<'TOML'
description = "Link the current project to backq (Gemini CLI)"
prompt = """
1. Run this in the shell and report its output: python3 ROOT_PATH_HERE/adapters/gemini/sync.py "$PWD" --plugin backq
2. Then follow .gemini/skills/backq-setup/SKILL.md step by step.
"""
TOML
sed -i '' "s|ROOT_PATH_HERE|${plugin_root}|g" "$backq_dir/setup.toml" 2>/dev/null || sed -i "s|ROOT_PATH_HERE|${plugin_root}|g" "$backq_dir/setup.toml"

echo "installed: $backq_dir/setup.toml"
echo "installed: $target"
echo "plugin root: $plugin_root"
echo "open a Gemini CLI session in a project and run: /agent-workflow:setup"
