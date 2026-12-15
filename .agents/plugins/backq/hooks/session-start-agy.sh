#!/usr/bin/env bash
# Antigravity SessionStart hook: print the linked backq project's open tickets as an injected systemMessage.
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
plugin_root="$(cd "$here/.." && pwd)"
payload="$(cat || true)"

project_dir=""
if command -v jq >/dev/null 2>&1 && [ -n "$payload" ]; then
  project_dir="$(printf '%s' "$payload" | jq -r '.cwd // .workspacePaths[0] // empty' 2>/dev/null || true)"
elif command -v python3 >/dev/null 2>&1 && [ -n "$payload" ]; then
  project_dir="$(printf '%s' "$payload" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("cwd") or (d.get("workspacePaths") or [""])[0])' 2>/dev/null || true)"
fi
project_dir="${project_dir:-.}"

out="$("$plugin_root/skills/backq/scripts/open-tickets" "$project_dir" 2>&1 || true)"
if [ -z "$out" ]; then
  printf '{}\n'
  exit 0
fi

if command -v jq >/dev/null 2>&1; then
  jq -Rn --arg msg "$out" '{injectSteps:[{systemMessage:{systemMessage:$msg}}]}'
elif command -v python3 >/dev/null 2>&1; then
  python3 -c 'import json,sys; print(json.dumps({"injectSteps":[{"systemMessage":{"systemMessage":sys.argv[1]}}]}))' "$out"
else
  printf '{}\n'
fi
