[English](README.md) | [简体中文](README.zh-CN.md)

# Agent state and inference

Own task context, prompt construction, symbolic managers, model interaction and snapshots.

## Interfaces and ownership

load_agent(config, type) calls the selected factory with normalized config. MUSEAgent exposes reset, init_task_context, prepare_step, parse_step, feed_observation, cleanup_task, training-data extraction and snapshot/restore methods. The built-in engine also consumes its symbolic managers, tokenizer and inference_runtime directly.

## Configuration

agent.agent_type selects base, dp or a registered factory. agent.action_format is python for AppWorld or text for tagged BFCL/Multi-Hop Reasoning actions. Model topology belongs to model_runtime, while generation and context settings remain under agent and context_manager. Symbolic stores are selected with experience.type, general_principles.type and functional_toolset.type. Absent, null or enabled:false sections attach empty read/lifecycle adapters without loading their implementations. A tool-only configuration can still lazily load the independent embedding provider needed for retrieval.

## How to extend

Register under agent. Subclass the default Agent when retaining its stores, or pair a fundamentally different Agent with a custom engine and rollout manager. For a different action protocol, preserve the relationship between executed actions, saved context and training responses. text_action removes thinking content without stripping tool/answer tags.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Isolate state by rollout UID and clean it up after completion. Snapshot mutable symbolic state. A remote generation API alone does not satisfy the default engine contract. Test parsing, per-task cleanup and snapshot round trips before GPU integration.

Training-sample length checks read `prompt_ids` and `response_ids` from trajectory records, with legacy field aliases retained for external callers. Samples above `context_manager.max_model_len` discard the trajectory and still release its task context.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | `load_agent`. Lazy public Agent exports. |
| [action_codecs.py](action_codecs.py) | `text_action`. Action transport helpers for environments that consume assistant text. |
| [base_agent.py](base_agent.py) | `extract_final_answer`, `output_parsing`, `MUSEAgent` |
| [dp_agent.py](dp_agent.py) | `MUSEDPAgent`. Compatibility name for the unified asynchronous MUSE Agent. |
| [inference_runtime.py](inference_runtime.py) | `SyncAgentInferenceAdapter`, `StandaloneAsyncVLLMRuntime`, `AgentInferenceRuntime`. Agent-owned access to shared or standalone asynchronous vLLM inference. |
