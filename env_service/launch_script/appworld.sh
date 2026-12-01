#!/bin/bash

PORT=${1:-8080}
echo "🚀 Starting AppWorld Server on Port: $PORT"


# Adjust to your own AppWorld data path if needed
# Apply the installed default path detection
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
BEYONDAGENT_DIR="$(dirname "$(dirname "$ENV_SERVICE_DIR")")"
APPWORLD_ROOT="${APPWORLD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../environments/appworld" && pwd)}"
export APPWORLD_ROOT
echo "APPWORLD_ROOT: $APPWORLD_ROOT"

#
export RAY_ENV_NAME=appworld


# Get the absolute directory containing this script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# Navigate to the project root (env_service)
PROJECT_ROOT="$SCRIPT_DIR/../../"
cd "$PROJECT_ROOT"

# Set PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# Print the working directory and PYTHONPATH for debugging
echo "Current working directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"

# Run the Python command
# exec python -m env_service.env_service --env appworld --portal 127.0.0.1 --port 8080
exec python -m env_service.env_service --env appworld --portal 127.0.0.1 --port "$PORT"
