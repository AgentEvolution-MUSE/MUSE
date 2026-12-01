#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${BFCL_CONDA_ENV:-bfcl}"
SOURCE_DIR="${BFCL_SOURCE_DIR:-$SCRIPT_DIR/gorilla}"
if ! conda info --envs | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -n "$ENV_NAME" python=3.11 -y
fi
# Reuse existing sources without an implicit git pull. BFCL_REV can pin a run.
if [[ ! -d "$SOURCE_DIR/.git" ]]; then
    git clone https://github.com/ShishirPatil/gorilla.git "$SOURCE_DIR"
fi
if [[ -n "${BFCL_REV:-}" ]]; then
    git -C "$SOURCE_DIR" checkout "$BFCL_REV"
fi
UPSTREAM="$SOURCE_DIR/berkeley-function-call-leaderboard"
conda run -n "$ENV_NAME" python -m pip install -e "$UPSTREAM"
conda run -n "$ENV_NAME" python -m pip install -r "$SCRIPT_DIR/requirements.txt"
mkdir -p "$SCRIPT_DIR/bfcl_eval"
cp -R "$UPSTREAM/bfcl_eval/data/." "$SCRIPT_DIR/bfcl_eval/"
cd "$SCRIPT_DIR"
conda run -n "$ENV_NAME" python bfcl_dataprocess.py
# Record the upstream source used for this local installation.
git -C "$SOURCE_DIR" rev-parse HEAD > "$SCRIPT_DIR/bfcl_data/upstream_revision.txt"
echo "BFCL prepared. Start with: conda run -n $ENV_NAME bash $SCRIPT_DIR/../../launch_script/bfcl.sh"
