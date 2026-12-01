[English](README.md) | [简体中文](README.zh-CN.md)

# Experience generation and memory

Generate reusable task-level experience, retrieve relevant entries and maintain utility/provenance across evolution rounds.

## Interfaces and ownership

ExperienceGenerator prepares prompts and parses proposals. ExperienceManager provides proposal, commit, retrieval, utility updates, pruning, save/load and embedding access. experience_policy computes task-delta signals, and synthetic_guard protects generated-task handling.

## Configuration

experience configures generation, embeddings, reranking and memory, and experience.type selects the experience registry factory, defaulting to base. If the section is absent, null or enabled:false, its implementation is not imported or constructed and an empty read/lifecycle adapter is attached. engine.evolve_experience independently enables evolution and requires an enabled experience section. Embedding and reranking model paths resolve through the repository path resolver.

## How to extend

Register a store factory under experience. It receives config and must satisfy the manager contract consumed by the Agent and Evolver. Select it with experience.type. Replace engine.evolvers.experience independently to change proposal/verification/update logic while reusing a store. A new memory representation requires consistent changes to generation parsing, retrieval documents, persistence and Agent snapshots.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Preserve stable IDs and source-task relationships. Test stale sources, synthetic provenance, utility updates, retrieval and save/load/rollback. Avoid loading embedding models for pure policy tests.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | MUSE Modules - Modular components for agent evolution |
| [experience_generator.py](experience_generator.py) | `ExperienceGenerator` |
| [experience_manager.py](experience_manager.py) | `ExperienceManager` |
| [experience_policy.py](experience_policy.py) | `TaskDeltaUtilitySignals`, `SyntheticExperienceAdmission`, `compute_task_delta_utility_signals`, `recompute_experience_frequencies`, `record_dynamic_experience_retrievals`, `collect_dynamic_experience_ids_by_tid`. Pure policy helpers shared by experience verification and retrieval. |
| [synthetic_guard.py](synthetic_guard.py) | `is_synthetic_content`, `content_fingerprint`, `constraint_messages`, `parse_constraint_audit`, `audit_constraint_batch`, `constraint_audit_passed`. Synthetic-content-only admission and applicability contracts. |
