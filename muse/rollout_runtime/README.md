[English](README.md) | [简体中文](README.zh-CN.md)

# Asynchronous interaction runtime

Schedule bounded concurrent trajectories with explicit request states, backends, deadlines and metrics.

## Interfaces and ownership

RolloutAdapter defines environment parameters, initialization, inference request building, action parsing, observation handling, optional judging, finalize and idempotent cleanup. EnvironmentBackend supplies create/step/evaluate/release, and InferenceBackend supplies generate/abort/shutdown. contracts.py owns state and error records.

## Configuration

rollout_runtime controls admission, operation concurrency and deadlines. model_runtime controls capacity. The selected rollout manager wires adapters and backends.

## How to extend

Implement a backend for transport/model changes or an adapter for interaction semantics, then inject through a rollout manager. Keep retries owned by the gateway and model requests identified by request_id/rollout_uid. Concrete vLLM and VERL modules serve as backend-specific implementation dependencies.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

A timeout can leave action execution state unknown, and replaying state-changing actions can duplicate effects. Cleanup must tolerate repeated calls. Test phase transitions, cancellation, bounded admission, retries and terminal accounting with deterministic backends before live model tests.

Choice-logprob backends combine distinct token variants of the same label with stable `logsumexp`. The result preserves label probability mass across native generation, single HTTP requests and batched HTTP requests.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Lightweight, event-driven rollout runtime. |
| [adapter.py](adapter.py) | `RolloutAdapter`. Business hooks consumed by the generic rollout coordinator. |
| [choice_logprobs.py](choice_logprobs.py) | `add_choice_logprob`. Stable aggregation of token variants into label log probabilities. |
| [contracts.py](contracts.py) | `RolloutPhase`, `RolloutStatus`, `InferenceKind`, `RolloutInfrastructureError`, `RolloutRequest`, `RuntimeErrorInfo`. Dependency-free contracts for the asynchronous rollout runtime. |
| [coordinator.py](coordinator.py) | `EnvTaskGate`, `RolloutCoordinator`, `RolloutLifecycle`. Concurrency coordination for event-driven rollouts. |
| [environment.py](environment.py) | `EnvironmentTransportError`, `EnvironmentNotSubmittedError`, `EnvironmentRequestTimeout`, `EnvironmentBackend`, `EnvInitResult`, `EnvStepResult`. Awaitable environment boundary with bounded concurrency and one retry owner. |
| [generation_details.py](generation_details.py) | `generation_details`. Small, opt-in generation diagnostics that avoid inferring unavailable finish reasons. |
| [inference.py](inference.py) | `BrokerDrainingError`, `DuplicateInferenceRequestError`, `InferenceRequestTimeout`, `InferenceDrainTimeout`, `InferenceShutdownTimeout`, `InferenceRoutingError`. Fair asynchronous admission and routing for model inference requests. |
| [inference_failures.py](inference_failures.py) | `InferenceTransportError`, `requires_inference_restart`. Identify dead inference runtimes without importing Ray or vLLM on the driver. |
| [metrics.py](metrics.py) | `RuntimeMetrics`. Small dependency-free latency metrics for rollout phases. |
| [prompt_builder.py](prompt_builder.py) | `normalize_token_ids`, `PromptSnapshot`, `PromptBuildResult`, `snapshot_agent_prompt`, `PromptBuildExecutor`. Bounded CPU prompt construction for the asynchronous rollout runtime. |
| [runtime_config.py](runtime_config.py) | `AsyncRolloutRuntimeConfig`. Validated configuration for the unified rollout runtime. |
| [verl_lifecycle.py](verl_lifecycle.py) | `VerlWorkerGroup`, `VerlRolloutResourcePool`, `VerlRolloutLifecycle`. Lifecycle bridge between MUSE and the hybrid trainer/rollout engines of verl. |
| [verl_vllm_backend.py](verl_vllm_backend.py) | `VerlServerClient`, `VerlChoiceLogprobError`, `VerlChoiceLogprobHTTPClient`, `VerlVLLMBackend`. Inference backend for Engine-runtime-owned asynchronous vLLM servers. |
| [vllm_backend.py](vllm_backend.py) | `VLLMDependencyError`, `VLLMIncompleteOutputError`, `VLLMAsyncBackend`. vLLM 0.17.1 asynchronous inference backend. |
