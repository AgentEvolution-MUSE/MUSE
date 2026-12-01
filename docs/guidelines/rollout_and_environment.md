[English](rollout_and_environment.md) | [简体中文](rollout_and_environment.zh-CN.md)

# Rollout and Environment Runtime

MUSE separates rollout orchestration from environment execution. The rollout runtime owns request state, inference scheduling, prompt assembly, and result contracts. The environment service owns benchmark-specific transitions.

## Runtime Components

The main packages are:

- `muse/rollout_runtime/`
- `muse/rollout_manager/`
- `muse/env_manager/`
- `env_service/`
- `muse/agents/`

The asynchronous rollout path is canonical. The synchronous manager remains available for compatibility and narrow debugging.

## Rollout Lifecycle

`RolloutRequest`, `RolloutState`, and `RolloutResult` define the caller/runtime boundary. Each request moves through validated `RolloutPhase` transitions for environment initialization, inference, environment steps, judging, finalization, release, and terminal states.

```text
task request
    |
    v
wait for task-specific environment gate
    |
    v
initialize isolated environment session
    |
    v
build base + task + symbolic prompt
    |
    v
batched inference <-> environment steps
    |
    v
judge and finalize structured result
    |
    v
release environment and runtime resources
```

The runtime checks requested phase transitions and rejects transitions outside the lifecycle contract.

The paper measures exploration cost from fresh symbolic-refinement and model-refinement trajectories. Runtime records also cover evaluation, supervision construction, and verification. Keep these purposes separate when aggregating the reported exploration-rollout metric.

## Concurrency and Isolation

`EnvTaskGate` serializes access to the same environment task identity while unrelated tasks proceed concurrently. The coordinator tracks each request independently, so a timeout or environment failure remains localized.

The inference broker separates action generation, judging, supervision generation, and log-probability workloads. This avoids coupling environment concurrency to one model call type.

## Prompt Assembly

The prompt builder combines:

1. Task query and current environment state.
2. The base agent system prompt.
3. Task-specific symbolic context.
4. Current policy conversation history.

Symbolic delivery metadata is attached to rollout results for asset accounting, conflict diagnostics, and tool runtime observation.

## Environment Ownership

`EnvManager` starts, checks, restarts, and stops the environment server. It monitors memory pressure and releases environment resources before heavy model operations.

The service layer under `env_service` exposes common lifecycle operations while adapters implement benchmark behavior. The paper release includes the AppWorld environment.

See [Environment Service Interface](../../env_service/interface.md) for HTTP contracts.

## Configuration

```yaml
env:
  type: appworld
  port: 8099
  launch_script: env_service/launch_script/appworld.sh
  max_workers: 32

rollout_runtime: {}
evaluation: {}
agent: {}
model_runtime: {}
```

Worker count must fit environment CPU and memory cost, not only GPU batch size. Keep model topology under `model_runtime`.

## Failure Diagnosis

When a job appears stuck, inspect:

1. Environment boot log and health endpoint.
2. Rollout phase counts and pending requests.
3. Environment gate ownership.
4. Inference broker queues.
5. Per-request timeout and retry records.
6. Scheduler state and process exit status.

Common causes include Ray startup timeouts, invalid Conda paths, stale environment processes, excessive concurrency, or a request waiting on a task gate. Deprecation warnings are not failures unless followed by a traceback or failed health check.

## Extension Boundary

Add benchmark behavior behind the environment interface. Generic rollout code should depend on task, step, reset, judge, and cleanup contracts instead of importing benchmark implementations directly.

