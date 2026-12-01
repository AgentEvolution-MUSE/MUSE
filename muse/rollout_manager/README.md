[English](README.md) | [简体中文](README.zh-CN.md)

# Rollout manager factories

Adapt Agent/environment business logic to trajectory execution. async is the current runtime integration, with sync compatibility retained.

## Interfaces and ownership

load_rollout_manager(config, agent, env_manager, supervision_generation_manager=None, type="sync", run_dir=None, **kwargs) constructs the selected implementation. The public read-only mapping and loader share one registry. Membership and iteration do not import factories.

## Configuration

engine.rollout_manager selects an implementation, while rollout_runtime supplies concurrency and deadlines. Preserve run_rollout inputs and the records expected by the chosen engine.

## How to extend

Register under rollout_manager. Reuse the runtime coordinator when only action/observation semantics change. For memory-shared inference, also implement backend binding, unbinding and probing consumed by ModelRuntimeCoordinator.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Keep rollout IDs, environment task IDs, score/success, and training records aligned. Preserve completed work across retryable failures. Test cancellation, duplicate task concurrency, partial failures, and shutdown alongside successful trajectories.

`SyncRolloutManager.async_run_rollout` runs the synchronous state machine in a worker thread for asynchronous Evolvers. Both built-in managers expose a one-token inference probe for checkpoint recovery and preserve the original Agent sampling parameters. The async manager defers supervision-explorer binding while inference is offloaded and refreshes it when both inference and the environment are available.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | `load_rollout_manager`. Rollout manager registry with lazy imports. |
| [async_rollout_manager.py](async_rollout_manager.py) | `TrainingRolloutAdapter`, `AsyncInferenceBridge`, `AsyncRolloutManager`. Training/evaluation adapter for the unified asynchronous rollout runtime. |
| [base.py](base.py) | `BaseRolloutManagerDeprecated`, `BaseRolloutManager` |
| [judge_dispatch.py](judge_dispatch.py) | `dispatch_judge_requests`. Method-aware dispatch for asynchronous outcome judge requests. |
| [sync_rollout_manager.py](sync_rollout_manager.py) | `SyncRolloutManager` |
