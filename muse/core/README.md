[English](README.md) | [简体中文](README.zh-CN.md)

# Engine orchestration and lifecycle

Assemble components and provide evaluation, exploration, runtime ownership, artifacts and checkpoint arbitration. The reference algorithm policy lives in recipes.

## Interfaces and ownership

A registered engine receives normalized config, implements run() and should implement close(). The built-in engine exposes evolve_component(name, rollout_num=None), evaluate_tasks, run_full_evaluation and run_training_set_exploration. ModelRuntimeCoordinator owns worker binding, recovery and restoration. SharedModelRuntimeState supplies configuration, model artifacts and rollback state for shared inference when weight training is absent.

## Configuration

engine.recipe selects policy and engine.evolvers selects implementations for fixed slots. Built-in run modes are evaluation, evolution_once and online. training.weight_sync_mode=memory activates the shared VERL worker backend without requiring MUSEModelWeightTrainer, reward processing or replay. Shared worker actor/optimizer and hardware settings remain necessary under training/model_runtime. An explicitly enabled evolution route requires its corresponding enabled module section.

## How to extend

Call evolve_component from recipes to invoke symbolic updates. It runs a symbolic component with the existing exploration budget, context, and verification audit path. An explicit rollout_num must be positive. Model-weight updates have a separate lifecycle. Register an engine for different online triggers, initialization, or additional component categories.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Preserve global-best metrics, deployed evidence, durable model paths and checkpoint retention. Both standalone and memory-shared symbolic/evaluation runs can omit weight training. Shared inference retains the existing worker backend and its configuration requirements. Test lifecycle with deterministic fake ports and validate real GPU workers separately.

`MUSEEvolutionEngine.close()` closes the environment manager alongside runtime components, artifacts and log capture. Each cleanup stage remains reachable when an earlier stage raises an exception. Custom environment managers should provide `close()` to release their service processes and task resources.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | `load_engine`. Public Engine factory. |
| [artifact_writer.py](artifact_writer.py) | `ArtifactQueueFullError`, `ArtifactWriter` |
| [checkpoint_retention.py](checkpoint_retention.py) | `prune_evolution_checkpoints`. Remove unreferenced per-round archives after deployment arbitration. |
| [evaluation_selection.py](evaluation_selection.py) | `select_evaluation_tasks` |
| [evolution_engine.py](evolution_engine.py) | `get_configured_agent_type`, `should_request_supervision_refresh`, `str_to_data_id`, `MUSEEvolutionEngine` |
| [global_best_checkpoint.py](global_best_checkpoint.py) | `MetricDecision`, `EvaluationMetrics`, `compare_evaluation_metrics`, `ConvergenceTracker`, `GlobalBestCheckpoint` |
| [model_runtime_coordinator.py](model_runtime_coordinator.py) | `WorkerRuntime`, `ModelRuntimeCoordinator`. Engine-owned model runtime lifecycle for Agent rollout and VERL training. |
| [oracle_supervision.py](oracle_supervision.py) | `OracleSupervisionSelection`, `select_oracle_supervision`, `training_task_budget`. Fixed task-label budgets, independent from unlabeled environment access. |
| [record_paths.py](record_paths.py) | `resolve_record_root`. Artifact-root helpers shared by Engine launch and lightweight tests. |
| [run_log_capture.py](run_log_capture.py) | `RunLogCapture`. Mirror timestamped stdout, stderr, and progress-bar output into `<run_dir>/run.log`. |
