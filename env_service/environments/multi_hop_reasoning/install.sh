#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MULTI_HOP_REASONING_FAISS_BACKEND="${MULTI_HOP_REASONING_FAISS_BACKEND:-gpu}"

if [[ "$MULTI_HOP_REASONING_FAISS_BACKEND" != "gpu" && "$MULTI_HOP_REASONING_FAISS_BACKEND" != "cpu" ]]; then
  echo "MULTI_HOP_REASONING_FAISS_BACKEND must be gpu or cpu, got: $MULTI_HOP_REASONING_FAISS_BACKEND" >&2
  exit 2
fi

# Some Conda packages install deactivate hooks that read optional variables.
# Temporarily disable nounset while Conda sources/reactivates those hooks.
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda info --envs | grep -w "multi_hop_reasoning" >/dev/null 2>&1; then
  conda create -n multi_hop_reasoning python=3.11 -y
fi

conda activate multi_hop_reasoning

# Remove stale Conda variants before pip cleanup. This matters when repairing an
# environment that previously mixed faiss-cpu and faiss-gpu.
mapfile -t CONDA_FAISS_PACKAGES < <(
  conda list | awk '$1 ~ /^(faiss|faiss-cpu|faiss-gpu|libfaiss)$/ {print $1}' | sort -u
)
if (( ${#CONDA_FAISS_PACKAGES[@]} )); then
  conda remove -y "${CONDA_FAISS_PACKAGES[@]}"
fi
python -m pip uninstall -y faiss-cpu faiss-gpu faiss-gpu-cu12 >/dev/null 2>&1 || true

if [[ "$MULTI_HOP_REASONING_FAISS_BACKEND" == "gpu" ]]; then
  conda install -y --override-channels \
    -c pytorch -c nvidia -c conda-forge \
    python=3.11 \
    pytorch=2.5.1 \
    pytorch-cuda=12.1 \
    faiss-gpu=1.8.0=py3.11_h4c7d538_0_cuda12.1.1
else
  conda install -y --override-channels -c pytorch -c conda-forge \
    python=3.11 pytorch=2.5.1 cpuonly
  python -m pip install faiss-cpu==1.8.0.post1
fi
set -u

python -m pip install -r "$SCRIPT_DIR/requirements.txt"

if [[ "${MULTI_HOP_REASONING_INSTALL_RETRIEVER:-1}" == "1" ]]; then
  python -m pip install -r "$SCRIPT_DIR/requirements-retriever.txt"
  # python "$REPO_ROOT/scripts/verify_multi_hop_reasoning_environment.py" \
  #   --faiss-backend "$MULTI_HOP_REASONING_FAISS_BACKEND"
fi

echo "Multi-Hop Reasoning environment installed with FAISS backend: $MULTI_HOP_REASONING_FAISS_BACKEND"
echo "Download datasets from the repository root with:"
echo "  conda run -n multi_hop_reasoning python scripts/download_multi_hop_reasoning_data.py"
echo "  conda run -n multi_hop_reasoning python scripts/download_multi_hop_reasoning_retriever.py"
echo "  conda run -n multi_hop_reasoning python scripts/build_multi_hop_reasoning_retriever.py --index-type sq8 --device cuda:0"
