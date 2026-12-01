#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
model_root=${MUSE_MODEL_ROOT:-"$repo_root/models"}
case "$model_root" in /*) ;; *) model_root="$repo_root/$model_root" ;; esac
policy=${1:-Qwen/Qwen3.5-9B}
case "$policy" in
    Qwen/Qwen3.5-9B|Qwen/Qwen3.5-27B) ;;
    *) printf 'Usage: bash download_model.sh [Qwen/Qwen3.5-9B|Qwen/Qwen3.5-27B]\n' >&2; exit 2 ;;
esac
hf download "$policy" --local-dir "$model_root/${policy##*/}"
hf download Qwen/Qwen3-Embedding-0.6B --local-dir "$model_root/Qwen3-Embedding-0.6B"
hf download Qwen/Qwen3-Reranker-0.6B --local-dir "$model_root/Qwen3-Reranker-0.6B"
hf download cross-encoder/nli-deberta-v3-base --local-dir "$model_root/cross-encoder/nli-deberta-v3-base" --exclude 'onnx/*'
