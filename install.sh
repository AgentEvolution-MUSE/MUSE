#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Installing Qwen3.5 environment..."
echo

# ---- Step 1. Check Conda installation ----
if ! command -v conda &> /dev/null; then
    echo "❌ Conda is not installed or not found in PATH."
    echo "Please install Miniconda or Anaconda first:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# ---- Step 2 & 3. Check and Create environment ----
ENV_NAME="qwen35"
if conda info --envs | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "⚠️  Environment '$ENV_NAME' already exists. Skipping creation..."
else
    echo "📦 Creating environment '$ENV_NAME'..."
    conda create -y -n "$ENV_NAME" python=3.11
fi

# ---- Step 4. Activate environment ----
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# ---- Step 5. Install CUDA toolkit ----
echo
echo "🚀 Installing CUDA toolkit ..."
conda install -y -c nvidia cuda-toolkit=12.8

# ---- Step 6. Install Python dependencies ----
if [[ ! -f requirements.txt ]]; then
    echo "⚠️  No requirements.txt found in current directory. Please check your working directory."
    exit 1
else
    echo
    echo "📥 Installing packages from requirements.txt ..."
    pip install -U -r requirements.txt
fi

# ---- Step 7. Install FlashAttention packages ----
echo
echo "⚙️  Installing flash-attn libraries ..."

export MAX_JOBS=4
pip install -U --verbose flash-attn==2.8.3 ring-flash-attn --no-build-isolation

# ---- Step 8. Install vLLM and VERL(with manylinux fallback) ----
echo
echo "🧠 Installing vLLM 0.17.1 ..."
VLLM_WHL_URL="${VLLM_WHL_URL:-https://files.pythonhosted.org/packages/18/28/f85e67b390082481298e27a5c9f1da540d2d5abb1a06a594545cdc320818/vllm-0.17.1-cp38-abi3-manylinux_2_31_x86_64.whl}"

if pip install "$VLLM_WHL_URL"; then
    echo "✅ vLLM installed successfully from URL."
else
    echo "⚠️  Direct installation failed (likely glibc version mismatch)."
    echo "⬇️  Downloading wheel to apply manylinux compatibility hack..."

    # Use curl to fetch the wheel
    curl -o vllm-0.17.1-cp38-abi3-manylinux_2_31_x86_64.whl "$VLLM_WHL_URL"

    echo "🔄 Renaming manylinux_2_31 to manylinux_2_28..."
    mv vllm-0.17.1-cp38-abi3-manylinux_2_31_x86_64.whl vllm-0.17.1-cp38-abi3-manylinux_2_28_x86_64.whl

    echo "📦 Installing the patched wheel..."
    pip install vllm-0.17.1-cp38-abi3-manylinux_2_28_x86_64.whl

    echo "🧹 Cleaning up local wheel file..."
    rm -f vllm-0.17.1-cp38-abi3-manylinux_2_28_x86_64.whl
fi

echo "🧠 Installing VERL 0.8.0.dev0 from locked Commit source..."
# Format: git+repository_url@commit_hash
pip install git+https://github.com/verl-project/verl.git@cdd9014f28317fb9691574a662957f5a76dc0fdd

# ---- Step 9. Force Reinstall Transformers ----
echo
echo "🔧 Fixing dependencies: Installing transformers==5.7.0 for Qwen3.5 support ..."
# Required for Qwen3.5 support. Pip may report a metadata warning against the transformers<5 constraint of vllm 0.17.1.
pip install transformers==5.7.0

# ---- Step 10. Finish ----
echo
echo "✅ Installation complete!"
echo "Environment '$ENV_NAME' is ready for MUSE! Please follow the rest instructions to start training."
echo
echo "To activate it later, run:"
echo "  conda activate $ENV_NAME"
echo


echo
echo "Install appworld env"
bash env_service/environments/appworld/setup.sh
echo "Install appworld Complete"
