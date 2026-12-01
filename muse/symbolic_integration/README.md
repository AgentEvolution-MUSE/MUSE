[English](README.md) | [简体中文](README.zh-CN.md)

# Symbolic retrieval and delivery

Retrieve experience/principle/tool candidates, select and pack them into prompt budgets, and record delivered assets.

## Interfaces and ownership

SymbolicIntegrationManager builds dynamic/static prompts and materializes assets. RagCandidate and trace models describe inputs/results. Retrieval, selection, packing, provenance and context caching are separate modules.

## Configuration

context_manager.rag_injection controls delivery and budgets. Dynamic deployment and static verification have distinct provenance requirements.

## How to extend

For selection experiments, change selector/packing while preserving candidate identity and traces. Adding an asset type requires updating the supported type set, retrieval, rendering, packing and Agent snapshots alongside Evolver registration.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Keep token estimates and actual budgets aligned. Distinguish storage, retrieval, delivery and demonstrated invocation. Test empty banks, conflicts, duplicate IDs, cache invalidation, budget exhaustion and static A/B provenance.

The NLI pipeline requests all class scores through `top_k=None`. Contradiction filtering compares both premise directions and retains the configured contradiction threshold.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | `load_symbolic_integration_manager`. Lazy public exports for symbolic integration. |
| [context_cache.py](context_cache.py) | `KnowledgeRevision`, `SymbolicContextKey`, `SymbolicContextCache` |
| [models.py](models.py) | `RagCandidate`, `RagDrop`, `RagTrace`, `DynamicPromptResult`. Typed candidates and audit traces for symbolic context delivery. |
| [observability.py](observability.py) | `delivery_anomalies`, `summarize_symbolic_delivery`. Small, dependency-free helpers for Symbolic delivery observability. |
| [packing.py](packing.py) | `pack_complete_blocks`. Atomic prompt packing for symbolic assets. |
| [provenance.py](provenance.py) | `SymbolicProvenancePolicy`, `provenance_candidate_filter`. Trainer-scoped provenance observations for Symbolic context delivery. |
| [retrieval.py](retrieval.py) | `retrieve_experiences_and_tools`. Shared retrieval primitives for symbolic assets. |
| [selector.py](selector.py) | `select_candidates`, `refill_candidates`. Type-aware soft-quota selection for symbolic RAG candidates. |
| [static_verification.py](static_verification.py) | `build_closed_book_assets`, `build_isolated_ab_assets`, `build_replacement_ab_assets`. Immutable asset preparation for strict symbolic control/test rollouts. |
| [symbolic_integration_manager.py](symbolic_integration_manager.py) | `SymbolicIntegrationManager`. Symbolic Context Manager - Clean symbolic context asset management. |
