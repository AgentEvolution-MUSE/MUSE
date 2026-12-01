[English](quick_start.md) | [简体中文](quick_start.zh-CN.md)

# Quick start

Install the pinned dependencies with `bash install.sh`. It also prepares the
separate AppWorld environment. Activate the policy environment with
`conda activate qwen35`.

## Paths and models

```bash
export MUSE_MODEL_ROOT=/path/to/models
export MUSE_OUTPUT_ROOT=/path/to/outputs
bash download_model.sh
```

The defaults are `<repository>/models` and `<repository>/outputs`. For the
27B symbolic comparisons, run `bash download_model.sh Qwen/Qwen3.5-27B`.
Keep these variables set when launching. The environment service discovers
Conda on PATH. `env.conda_activate_path` optionally selects an activation
script. Supply tracker credentials through `SWANLAB_API_KEY` or
`WANDB_API_KEY`, and configure your own workspace.

## Select and check an experiment

Select a configuration from the [configuration inventory](../../config/README.md). Main profiles are in
`config/appworld/qwen35_9b/`. 27B symbolic profiles are in
`config/appworld/qwen35_27b/`. Review GPU allocation and ports for your host.

```bash
python launch.py --config config/muse.yaml --check-config
bash launch.sh --config config/muse.yaml --dry-run
bash launch.sh --config config/muse.yaml --foreground
```

`--check-config` validates YAML, runtime aliases, and the environment launch
path. `--dry-run` displays shell-launch settings. Neither starts inference,
training, or the environment. The
foreground command starts the experiment. Omit `--foreground` for background
execution. `--no-conda` selects the current Python environment.

## Inspect results

Run records are written to `${MUSE_OUTPUT_ROOT}/records/<run_id>_MUSE/` and
checkpoints beneath `${MUSE_OUTPUT_ROOT}/checkpoints/`. Inspect evaluation
JSON, metacognitive decisions, symbolic verification, supervision generation
and global-best records. Environment boot logs remain under
`DebugLogs/appworld_boot_<port>.log` at the repository root.

For a baseline evaluation, select `config/appworld/qwen35_9b/base_model.yaml`.
For full MUSE, retain the metacognitive profile above. Its supplementary
supervision and component routing differ from the oracle-only Joint profile
`components/muse_joint.yaml`, even though both attain 54.76% Best SR in the paper.

See [Configuration](configuration.md), [Launcher](../launcher.md), and the
[subsystem guides](../index.md) for details.
