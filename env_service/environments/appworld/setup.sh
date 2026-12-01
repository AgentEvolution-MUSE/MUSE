#!/bin/bash

set -e
set -o pipefail

# Path detection
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
BEYONDAGENT_DIR="$(dirname "$(dirname "$ENV_SERVICE_DIR")")"
APPWORLD_ROOT="${APPWORLD_ROOT:-$SCRIPT_DIR}"
mkdir -p -- "$APPWORLD_ROOT"
APPWORLD_ROOT="$(cd -- "$APPWORLD_ROOT" && pwd)"
WORKSPACE_DIR="$BEYONDAGENT_DIR"


# 2. Configure environment variables
echo "📁 Configuring environment variables..."
export NODE_ENV=production
export WORKSPACE_DIR="$WORKSPACE_DIR"
export APPWORLD_ROOT="$APPWORLD_ROOT"
export PYTHONPATH="$BEYONDAGENT_DIR:$PYTHONPATH"



# 3. Create the Conda environment
if ! conda info --envs | grep -w "appworld" &>/dev/null; then
    echo "🐍 Creating Conda environment appworld (Python 3.11)..."
    conda create -n appworld python=3.11.0 -y
else
    echo "⚠️ Conda environment appworld already exists; delete or modify it. Creation was skipped this time."
fi

# 4. Install dependencies
echo "📦 Installing libcst..."
conda install -n appworld -y libcst gxx_linux-64 gcc_linux-64 sysroot_linux-64=2.17

echo "📋 Installing Python dependencies..."
# conda run -n appworld pip install -r "$SCRIPT_DIR/requirements.txt"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate appworld

# Patch: explicitly set environment variables if pip still cannot find the compiler
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++

pip install -r "$SCRIPT_DIR/requirements.txt"

# 5. Initialize appworld
echo "📁 Initializing appworld..."
# AppWorld CLI defaults to the current directory, including data downloads.
cd -- "$APPWORLD_ROOT"
conda run -n appworld appworld install

# Download the official AppWorld data into APPWORLD_ROOT.
echo "Downloading AppWorld data..."
conda run -n appworld appworld download data

echo "✅ Setup complete!"

echo ""
echo "👉 How to start:"
echo "----------------------------------------"
echo "source \$(conda info --base)/etc/profile.d/conda.sh"
echo "conda activate appworld"
echo "cd $BEYONDAGENT_DIR/env_service/launch_script"
echo "bash appworld.sh"
echo "----------------------------------------"
