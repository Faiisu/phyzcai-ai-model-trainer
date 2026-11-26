#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source .env
export MLFLOW_TRACKING_URI
exec .venv/bin/mlflow mcp run
