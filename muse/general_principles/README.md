[English](README.md) | [简体中文](README.zh-CN.md)

# Principle distillation and applicability

Manage structured principles, distillation, applicability judgments, provenance and verification history.

## Interfaces and ownership

GeneralPrincipleManager exposes proposal, commit, runtime applicability judgments, active-principle access, persistence and cache invalidation. config.py resolves defaults, and principle_policy and verification_history hold policy and history helpers.

## Configuration

general_principles configures the store and distillation, and general_principles.type selects the principle registry factory, defaulting to base. An absent, null or enabled:false section attaches an empty read/lifecycle adapter without importing or constructing the implementation. engine.evolve_general_principles enables evolution and requires an enabled section. Symbolic integration separately controls delivery.

## How to extend

Register a store factory under principle and select general_principles.type. The factory receives config, agent_async_inference_fn and agent_async_batch_inference_fn. Replace engine.evolvers.principle independently for proposal/acceptance experiments. A schema change requires matching parser, applicability, serialization and integration changes. Keep inference callbacks injectable for model-free parsing tests.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Track prompt delivery and runtime invocation separately from principle storage. Invalidate applicability caches when inputs change and preserve provenance in snapshots. Test malformed responses, inactive principles, persistence and rollback.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | MUSE Modules - Modular components for agent evolution |
| [config.py](config.py) | `resolve_general_principle_config`, `with_resolved_general_principles`. Canonical configuration resolution for General Principles. |
| [general_principle_manager.py](general_principle_manager.py) | `GeneralPrincipleManager` |
| [principle_distillation.py](principle_distillation.py) | `build_training_usage_contexts_by_experience`, `build_principle_distillation_messages`, `build_principle_repair_messages`, `parse_principle_distillation_json`, `normalize_principle_text`, `build_principle_retrieval_text`. Pure policies for structured Principle distillation. |
| [principle_policy.py](principle_policy.py) | `select_principle_candidates`, `build_principle_judge_pool`, `select_principle_verification_cohorts`, `select_applicable_only_principle_verification_cohort`, `prefilter_principle_judge_tasks`, `select_principle_verification_cohorts`. Dependency-free policies for Principle static A/B verification. |
| [verification_history.py](verification_history.py) | `is_valid_verification_result`, `reconstruct_verification_history`, `schedule_principle_verification`. Conservative, run-local Principle retry policy without model dependencies. |
