#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source .env
exec .venv/bin/mlflow ui \
  --backend-store-uri "$MLFLOW_TRACKING_URI" \
  --host 0.0.0.0 \
  --port "${MLFLOW_PORT:-5000}"
