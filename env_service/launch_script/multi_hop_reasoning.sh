#!/usr/bin/env bash
set -euo pipefail

PORT=${1:-${MULTI_HOP_REASONING_PORT:-9003}}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR/../.."
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

exec python -m env_service.environments.multi_hop_reasoning.service_launcher \
  --env-host "${MULTI_HOP_REASONING_HOST:-127.0.0.1}" \
  --env-port "$PORT"
