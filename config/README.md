[English](README.md) | [简体中文](README.zh-CN.md)

# Experiment configurations

The release profiles include English parameter descriptions.

- `muse.yaml`: standalone top-level entry point for the full MUSE pipeline (identical to `appworld/qwen35_9b/muse.yaml`).
- `appworld/qwen35_9b/`: top-level `muse.yaml`, `base_model.yaml`, and `vanilla_grpo.yaml`, plus RQ-aligned subdirectories `components/` (RQ2), `supervision/` (RQ3, including `oracle25_*.yaml` and `supplementary_oracle10/`), and `gating/` (RQ4 `always_on.yaml` and `random_gating.yaml`).
- `appworld/qwen35_27b/`: `base_model.yaml`, `experience.yaml`, `toolset.yaml`, `experience_principle.yaml`, and `muse_symbolic.yaml` for fixed-weight symbolic comparisons.

The 9B release profiles set inference TP=2, memory utilization 0.65, and concurrency 64, while the 27B profiles set TP=4, utilization 0.8, and concurrency 32.

The main experiments allow up to eight evolution rounds, draw oracle tasks from the 90-task APPWorld training split, and evaluate all 168 `test_normal` tasks. The nominal 25% condition selects 22 oracle tasks with seed 24. Preserve task selection and evaluation coverage when comparing a run with the paper.

Set `MUSE_MODEL_ROOT` and `MUSE_OUTPUT_ROOT` for local storage. The loader resolves `${MUSE_REPO_ROOT}` automatically. Supply tracker credentials through environment variables. Optional experience, general_principles and functional_toolset sections select stores through type (default base). Omit a section, set it to null, or set enabled:false to skip its implementation. An explicitly enabled engine evolution route requires its corresponding enabled section. The optional model_weight_trainer section holds type: base and weight-only algorithm/replay settings. training retains generic sampling and shared VERL worker settings, and runtime options remain under training/model_runtime. Legacy training.type remains readable when model_weight_trainer is absent. Memory-shared inference operates through SharedModelRuntimeState without constructing the weight trainer, reward calculator or replay buffer, while retaining the worker backend and actor/optimizer/hardware configuration requirements.

## Prototype extensions

New examples support `extends` (relative to the YAML file), with recursive mapping merge and list/scalar replacement. See [the extension guide](../docs/extending.md).

- `bfcl/evaluation.yaml`: BFCL multi-turn environment evaluation.
- `multi_hop_reasoning/evaluation.yaml`: Multi-Hop Reasoning evaluation with managed retrieval.
- `examples/single_pass.yaml`: a registered custom evolution recipe.

These profiles serve as starting points for algorithm development.
