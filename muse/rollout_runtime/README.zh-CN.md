[English](README.md) | [简体中文](README.zh-CN.md)

# 异步交互运行时

使用显式请求状态、后端、截止时间和指标，调度并发有界的轨迹。

## 接口与职责

RolloutAdapter定义环境参数、初始化、推理请求构建、动作解析、观测处理、可选判断、finalize和幂等清理。EnvironmentBackend提供create/step/evaluate/release，InferenceBackend提供generate/abort/shutdown。contracts.py定义状态和错误记录。

## 配置

rollout_runtime控制准入、操作并发和截止时间。model_runtime控制容量。所选rollout manager连接适配器与后端。

## 扩展方式

针对传输/模型变化实现后端，针对交互语义实现适配器，再通过rollout manager注入。重试由网关负责，模型请求通过request_id/rollout_uid标识。具体vLLM和VERL模块作为特定后端的实现依赖。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

请求超时可能导致动作的实际执行状态未知，直接重放会修改状态的动作容易引发重复副作用。清理逻辑必须满足幂等性，容忍重复调用。上线接入真实模型前，请先依托确定性后端测试阶段转换、任务取消、有界准入、重试与终态统计。

Choice-logprob 后端通过稳定的 `logsumexp` 合并同一标签的不同 token 变体，使原生生成、单条 HTTP 请求和批量 HTTP 请求保留一致的标签概率质量。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 轻量、事件驱动的rollout运行时。 |
| [adapter.py](adapter.py) | `RolloutAdapter`. 通用rollout协调器使用的业务钩子。 |
| [choice_logprobs.py](choice_logprobs.py) | `add_choice_logprob`。将 token 变体稳定聚合为标签对数概率。 |
| [contracts.py](contracts.py) | `RolloutPhase`, `RolloutStatus`, `InferenceKind`, `RolloutInfrastructureError`, `RolloutRequest`, `RuntimeErrorInfo`. 异步rollout运行时的无依赖契约。 |
| [coordinator.py](coordinator.py) | `EnvTaskGate`, `RolloutCoordinator`, `RolloutLifecycle`. 事件驱动rollout的并发协调。 |
| [environment.py](environment.py) | `EnvironmentTransportError`, `EnvironmentNotSubmittedError`, `EnvironmentRequestTimeout`, `EnvironmentBackend`, `EnvInitResult`, `EnvStepResult`. 可等待的环境边界，具有有界并发和唯一重试负责方。 |
| [generation_details.py](generation_details.py) | `generation_details`. 轻量、可选的生成诊断，不推断不可用的终止原因。 |
| [inference.py](inference.py) | `BrokerDrainingError`, `DuplicateInferenceRequestError`, `InferenceRequestTimeout`, `InferenceDrainTimeout`, `InferenceShutdownTimeout`, `InferenceRoutingError`. 模型推理请求的公平异步准入与路由。 |
| [inference_failures.py](inference_failures.py) | `InferenceTransportError`, `requires_inference_restart`. 无需在driver上导入Ray或vLLM即可识别失效推理运行时。 |
| [metrics.py](metrics.py) | `RuntimeMetrics`. rollout阶段的轻量、无依赖延迟指标。 |
| [prompt_builder.py](prompt_builder.py) | `normalize_token_ids`, `PromptSnapshot`, `PromptBuildResult`, `snapshot_agent_prompt`, `PromptBuildExecutor`. 异步rollout运行时的有界CPU提示构建。 |
| [runtime_config.py](runtime_config.py) | `AsyncRolloutRuntimeConfig`. 经验证的统一rollout运行时配置。 |
| [verl_lifecycle.py](verl_lifecycle.py) | `VerlWorkerGroup`, `VerlRolloutResourcePool`, `VerlRolloutLifecycle`. MUSE与verl混合trainer/rollout engine之间的生命周期桥接。 |
| [verl_vllm_backend.py](verl_vllm_backend.py) | `VerlServerClient`, `VerlChoiceLogprobError`, `VerlChoiceLogprobHTTPClient`, `VerlVLLMBackend`. Engine运行时管理的异步vLLM服务器的推理后端。 |
| [vllm_backend.py](vllm_backend.py) | `VLLMDependencyError`, `VLLMIncompleteOutputError`, `VLLMAsyncBackend`. vLLM 0.17.1异步推理后端。 |
