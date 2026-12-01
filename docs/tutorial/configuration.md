[English](configuration.md) | [简体中文](configuration.zh-CN.md)

# Configuration Guide

MUSE experiments are defined by YAML profiles. A profile describes the intended component combination, environment, model runtime, optimization settings, and subsystem policies.

## Canonical Profiles

Reference profiles are organized by model family:

```text
config/appworld/
├── qwen35_9b/
└── qwen35_27b/
```

Set local paths through environment variables. The released profiles include English descriptions of parameter roles. Profiles share the H200 hardware target. See the [configuration inventory](../../config/README.md) for available profiles.

## Top-Level Structure

The full pipeline profiles contain the following sections:

| Section                   | Responsibility                                                                      |
| ------------------------- | ----------------------------------------------------------------------------------- |
| `env`                   | Environment type, service port, startup command, workers, and retry policy             |
| `training`              | Task sampling, batch sizes, rollout counts, and shared VERL worker resources           |
| `model_weight_trainer`  | Optional weight-optimizer selection (`type: base`), reward algorithm, and replay policy |
| `evaluation`            | Evaluation sampling and execution settings                                             |
| `model_runtime`         | Canonical model path, tensor parallelism, context lengths, and GPU utilization         |
| `symbolic_embedding`    | Optional shared embedding model for tool/principle retrieval without an experience store |
| `agent`                 | Agent prompt, inference defaults, and input limits                                  |
| `experience`            | Experience generation, retrieval, reranking, utility, and pruning                   |
| `general_principles`    | Principle distillation, verification, applicability, retrieval, and lifecycle       |
| `functional_toolset`    | Tool mining, verification, retrieval, activation, runtime statistics, and pruning   |
| `context_manager`       | Unified symbolic retrieval, selection, conflict handling, and prompt budget         |
| `metacognitive_gating` | Evidence window, activation threshold, diagnosis, and routing controls              |
| `supervision_generator` | Synthetic-task generation, validation, selection, mixing, refresh, and retirement   |
| `engine`                | Evolution attempts, enabled update paths, record paths, and global orchestration    |
| `tracker`               | SwanLab, Weights & Biases, or local tracking settings                               |
| `rollout_runtime`       | Async rollout concurrency, inference, environment, and lifecycle controls           |

Some profiles also contain algorithm-specific sections consumed by the trainer.

## Component Declaration and Enable Flags

Runtime behavior is controlled by the `engine.evolve_*` flags and subsystem enable settings. Keep these settings aligned with the intended experiment.

When deriving an ablation profile:

1. Start from the closest canonical profile.
2. Update the experiment label and document the intended comparison.
3. Update the corresponding enable and evolution flags.
4. Remove no shared runtime settings unless the component exclusively owns them.
5. Run `python launch.py --config <profile.yaml> --check-config` to validate runtime aliases and the environment launch path.

## Model Runtime as the Source of Truth

New profiles should declare `model_runtime` for shared policy-runtime values such as:

- `model_path`.
- tensor-parallel size.
- model and response length limits.
- GPU memory utilization.
- runtime allocation behavior.

`muse.configuration` normalizes selected legacy fields, but new code and profiles should not introduce additional aliases.

## Paths and Credentials

`muse.paths.resolve_config_paths` expands variables in designated path fields
only. `MUSE_MODEL_ROOT` defaults to `<repository>/models`, `MUSE_OUTPUT_ROOT`
to `<repository>/outputs`, and `MUSE_REPO_ROOT` is derived from the installed
source tree. Relative paths resolve against the repository, regardless of the
launch directory. Bare Hugging Face IDs such as `Qwen/Qwen3.5-9B` are preserved. Prefix local relative model paths with `./` or `${MUSE_MODEL_ROOT}`. An unset
variable in a path raises an error before runtime initialization.

`env.conda_activate_path: null` selects `conda run` from PATH. An explicit path or
`CONDA_ACTIVATE_PATH` selects activation-script mode. Credential fields and
tracker workspace are empty in the distributed profiles.


The following values are machine-specific and should be reviewed on every host:

- policy and auxiliary model paths.
- Conda activation path.
- cache and scratch directories.
- environment launch script and port.
- record and checkpoint directories.
- scheduler resources.

Credentials should be supplied as environment variables:

```bash
export SWANLAB_API_KEY="..."
export WANDB_API_KEY="..."
```

## Evaluation Coverage

The paper evaluates all 168 APPWorld `test_normal` tasks after each round.
A smaller `evaluation.max_tasks` value supports a local smoke run but changes
the measured task population. Keep full coverage for paper comparisons and
retain round-0 and subsequent candidate evaluations for metric calculation.

## Resource Tuning

Tune resource values together instead of independently. The main coupled settings are:

- tensor parallelism and visible GPU count.
- model context length and maximum response length.
- rollout concurrency and environment workers.
- evaluation batch size and validation repetitions.
- GPU memory utilization and training phase residency.

Reducing only one batch size may not fix an out-of-memory failure if model residency or tensor parallelism still consumes the device budget.

## Validation Checklist

Before a long experiment, verify:

```text
[ ] every local path exists on the compute node
[ ] the environment port is free
[ ] visible GPU count matches tensor parallelism
[ ] engine evolution flags and subsystem settings match the intended experiment
[ ] record and checkpoint directories are writable
[ ] tracker credentials are available or tracking is disabled
[ ] a small rollout or evaluation completes successfully
```

Subsystem-specific configuration is explained in the relevant [guidelines](../index.md#framework-guidelines).
