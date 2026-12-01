[English](launcher.md) | [简体中文](launcher.zh-CN.md)

# Launcher Guide

`launch.py` is the canonical entry point for MUSE experiments. It accepts a single experiment profile and delegates runtime construction to the `muse` package.

## Table of Contents

- [Basic Usage](#basic-usage)
- [Startup Sequence](#startup-sequence)
- [Background Execution](#background-execution)
- [Shell Launcher and Cluster Jobs](#shell-launcher-and-cluster-jobs)
- [Shutdown and Recovery](#shutdown-and-recovery)
- [Common Failures](#common-failures)

## Basic Usage

```bash
python launch.py --config config/muse.yaml
```

The default profile is `config/muse.yaml` (standalone full MUSE profile). `--check-config` validates configuration without importing GPU runtime modules. Explicitly pass `--config` for reproducible experiments.

## Startup Sequence

The launcher performs the following steps:

1. Loads YAML, expands installation path variables and validates runtime aliases.
2. For normal execution, switches to the repository directory and configures logging.
3. Sets seed 24 for Python, NumPy, and PyTorch and configures deterministic cuDNN behavior.
4. Reads `engine.engine_type`, defaulting to `evolution`.
5. Calls `muse.load_engine(config, type=engine_type)`.
6. Executes `engine.run()`.
7. Calls `engine.close()` in a `finally` block when the method is available.

`--check-config` completes step 1 and checks the environment launch script, then exits before runtime initialization. It leaves model availability and GPU execution to subsequent runtime checks.

Both supported engine aliases currently construct `MUSEEvolutionEngine`. Implement new launch behavior behind the package interface instead of adding it directly to `launch.py`.

## Background Execution

```bash
mkdir -p RunningLogs
nohup python launch.py \
  --config config/muse.yaml \
  > RunningLogs/muse.log 2>&1 &
```

Supply credentials through environment variables:

```bash
export SWANLAB_API_KEY="..."
export WANDB_API_KEY="..."
```

Do not store API keys in shared YAML profiles or launch scripts.

## Shell Launcher and Cluster Jobs

[`launch.sh`](../launch.sh) provides an optional shell entry point for both local runs and scheduler jobs. It activates the Conda environment (unless `--no-conda` is passed), exports CUDA stub paths when present under `CONDA_PREFIX`, sets `FLASHINFER_JIT_DIR`, `RAY_TMPDIR`, `NCCL_DEBUG`, `NCCL_P2P_DISABLE`, and `TOKENIZERS_PARALLELISM` (all overridable via environment variables, plus `MUSE_CLEAR_FLASHINFER_CACHE=1` to clear the FlashInfer JIT cache before startup), and writes timestamped logs under `DebugLogs` by default.

```bash
bash launch.sh --config config/muse.yaml --cuda-devices 0,1,2,3 --dry-run
bash launch.sh --config config/muse.yaml --cuda-devices 0,1,2,3
```

Configure the following in your own job script and selected YAML:

- account, queue, and wall-time settings.
- Conda activation paths.
- model and cache paths.
- environment service port.
- visible GPU allocation.
- log and record directories.

Assign distinct service ports and align CUDA visibility with the GPU allocation in the selected profile.

## Shutdown and Recovery

`engine.close()` releases framework-owned resources after normal completion or an exception. Scheduler termination can still interrupt cleanup, so inspect the environment boot log and active Ray or vLLM processes before restarting a failed job.

Useful checks include:

```bash
qstat
lsof -i :9544
ps -ef | grep -E "appworld|ray|vllm" | grep -v grep
```

Check the port configured in the active YAML instead of assuming `9544`.

## Common Failures

- **Environment startup timeout:** inspect `DebugLogs/appworld_boot_<port>.log`, then verify the Conda activation path and Ray startup.
- **Model path error:** confirm every model path in `model_runtime`, `experience`, and symbolic consistency configuration exists on the compute node.
- **CUDA or vLLM initialization error:** compare the active environment with the versions pinned by `install.sh`.
- **No evolution route selected:** check the `engine.evolve_*` flags, subsystem enable settings, and the metacognitive routing record.
- **Tracker login blocks startup:** configure the API key through the environment or disable the tracker in the profile.

See [Quick Start](tutorial/quick_start.md) for a complete first run and [Configuration](tutorial/configuration.md) for profile semantics.
