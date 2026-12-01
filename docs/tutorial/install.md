[English](install.md) | [简体中文](install.zh-CN.md)

# Installation

This guide describes the reference environment for the provided MUSE profiles.

## Requirements

- Linux
- Conda
- Python 3.11
- NVIDIA GPUs
- CUDA 12.8 for the reference installation
- sufficient GPU memory for the selected model, context length, tensor parallelism, and rollout concurrency

The release profiles target H200 servers. The 9B profiles allocate four training GPUs and inference tensor parallelism of two. The fixed-weight 27B profiles allocate inference tensor parallelism of four. Adjust resource settings before launching on smaller machines.

## Install the Python Runtime

```bash
git clone https://github.com/AgentEvolution-MUSE/MUSE.git
cd MUSE
bash install.sh
conda activate qwen35
```

The installation script:

1. Creates or reuses the `qwen35` Conda environment.
2. Installs CUDA Toolkit 12.8.
3. Installs `requirements.txt`.
4. Installs FlashAttention and Ring FlashAttention.
5. Installs the pinned vLLM and veRL versions.
6. Installs the required Transformers version.
7. Invokes the AppWorld setup script.

Review `install.sh` before running it on a cluster with module-managed CUDA, restricted network access, or a pre-existing environment. Step 9 in `install.sh` deliberately pins `transformers==5.7.0` after `vllm==0.17.1` to support Qwen3.5 models. Pip may emit a metadata conflict warning against the `transformers<5` constraint declared by `vllm==0.17.1`, which is expected in this reference stack.

## Set Up AppWorld Separately

If the environment setup step was skipped or needs to be repeated:

```bash
cd env_service/environments/appworld
bash setup.sh
cd ../../..
```

The paper release supplies only the AppWorld adapter and its separate environment dependencies.
Setup installs data under `env_service/environments/appworld` by default,
matching the environment launcher. To select another location, export
`APPWORLD_ROOT` before setup and launch, and set `env.appworld_root` to the
same location if that field is present in the selected YAML.

## Download the Models

The canonical Qwen3.5-9B configuration expects a policy model and auxiliary retrieval models. Set `MUSE_MODEL_ROOT=/path/to/models` for the paths below, or run `bash download_model.sh` to download all four models directly into the configured model root:

```bash
hf download Qwen/Qwen3.5-9B \
  --local-dir /path/to/models/Qwen3.5-9B

hf download Qwen/Qwen3-Embedding-0.6B \
  --local-dir /path/to/models/Qwen3-Embedding-0.6B

hf download Qwen/Qwen3-Reranker-0.6B \
  --local-dir /path/to/models/Qwen3-Reranker-0.6B

hf download cross-encoder/nli-deberta-v3-base \
  --local-dir /path/to/models/cross-encoder/nli-deberta-v3-base \
  --exclude "onnx/*"
```

The NLI model is loaded through the Transformers PyTorch path, so the ONNX export is not required by the current implementation.

## Verify the Environment

```bash
python -c "import torch, transformers, vllm, verl; print(torch.cuda.is_available())"
```

The final value should be `True` on a GPU compute node. A login node may intentionally report no active CUDA device even when the environment is installed correctly.

Continue with [Quick Start](quick_start.md).
