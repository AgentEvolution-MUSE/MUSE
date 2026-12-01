#!/usr/bin/env bash
set -euo pipefail
PORT=${1:-8134}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BFCL_ENV_DIR="${BFCL_ENV_DIR:-$PROJECT_ROOT/env_service/environments/bfcl}"
export BFCL_DATA_PATH="${BFCL_DATA_PATH:-$BFCL_ENV_DIR/bfcl_data/multi_turn_base_processed.jsonl}"
# Retain the historical SPLID spelling for compatibility with prepared assets.
export BFCL_SPLID_ID_PATH="${BFCL_SPLID_ID_PATH:-$BFCL_ENV_DIR/bfcl_data/multi_turn_base_split_ids.json}"
export BFCL_ANSWER_PATH="${BFCL_ANSWER_PATH:-$BFCL_ENV_DIR/bfcl_eval/possible_answer}"
for path in "$BFCL_DATA_PATH" "$BFCL_SPLID_ID_PATH" "$BFCL_ANSWER_PATH"; do
    if [[ ! -e "$path" ]]; then
        echo "Missing BFCL asset: $path. Run env_service/environments/bfcl/setup.sh first." >&2
        exit 1
    fi
done
export RAY_ENV_NAME=bfcl
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"
exec python -m env_service.env_service --env bfcl --portal 127.0.0.1 --port "$PORT"
