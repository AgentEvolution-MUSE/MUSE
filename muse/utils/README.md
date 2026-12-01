[English](README.md) | [简体中文](README.zh-CN.md)

# Runtime diagnostics and helpers

Provide artifact naming, phase progress, rollout accounting, terminal formatting and trajectory balancing.

## Interfaces and ownership

Import focused functions from debug_artifacts, phase_progress, rollout_tracking, terminal_style and trajectory_balancer, which serve as implementation utilities.

## Configuration

Inputs are supplied by their callers without a separate plugin configuration.

## How to extend

Keep helpers explicit and small. Place domain scoring/evolution decisions in the owning subsystem. Reuse run-specific paths and stable rollout IDs for new artifacts.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Test empty/partial input, deterministic counts and concurrent artifact-name collisions. Diagnostics must not mutate accepted model or asset state, and experiment success is measured by evaluation metrics alongside progress counters.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |
| [debug_artifacts.py](debug_artifacts.py) | `write_evaluation_artifacts`, `write_symbolic_delivery_artifacts`, `allocate_symbolic_delivery_artifact_name`, `write_tool_evolution_artifact`, `write_principle_evolution_artifact`. Stable DebugEvalRecord subdirectory layout and JSON serialization. |
| [phase_progress.py](phase_progress.py) | `SequentialPhaseProgress`, `SwitchableStageProgress` |
| [rollout_tracking.py](rollout_tracking.py) | `build_rollout_source_metrics`. Tracking-only aggregation helpers for training rollouts. |
| [terminal_style.py](terminal_style.py) | `progress_colour`, `log_semantic` |
| [trajectory_balancer.py](trajectory_balancer.py) | `CodeCanonicalizer`, `get_traj_semantic_fingerprint`, `get_result_traj_semantic_fingerprint`, `balance_and_pad_batch` |
