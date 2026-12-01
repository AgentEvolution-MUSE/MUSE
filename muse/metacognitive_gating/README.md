[English](README.md) | [简体中文](README.zh-CN.md)

# Metacognitive diagnosis and routing

Construct deployment evidence windows, review capability gaps and route enabled components, while maintaining deterministic/random-budget controls and audit evidence.

## Interfaces and ownership

MetacognitiveGatingManager owns window updates, triggers, diagnose_and_route and reset. structured_routing validates evidence-backed routes, deployment_window owns selection, and review modules specialize evidence construction.

## Configuration

metacognitive_gating controls thresholds, diagnosis, routing modes and factory selection via `metacognitive_gating.type` (default `base`), while engine route switches bound available components.

## How to extend

Register a `metacognitive_gating` factory taking `(config, agent)` and select it through `metacognitive_gating.type` to replace trigger or routing policy without editing the engine. Implement a recipe to change within-round scheduling. When extending the built-in manager, update route schemas, evidence validation and reporting together.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Keep candidate outcomes distinct from deployed-state evidence. Invalid diagnosis must not silently trigger training. Test unresolved/all-disabled routes, rollback evidence, cooldown/window reset and reproducible random budgets.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | `load_metacognitive_gating_manager` |
| [deployment_window.py](deployment_window.py) | `DeploymentWindowSelector`. Outcome-blind rotation over observations of the currently deployed state. |
| [diagnosis_evidence.py](diagnosis_evidence.py) | `succeeded`, `failed_before_interaction`, `family_id`, `sample_cases`, `case_facts`, `strip_thinking`. Bounded, factual evidence and quality checks for metacognitive diagnosis. |
| [diagnostic_overview.py](diagnostic_overview.py) | `build_task_overview`. Small factual index before long diagnostic evidence, without inferred task recovery. |
| [learning_evidence.py](learning_evidence.py) | `collect_training_usage_contexts`, `build_learning_evidence`, `summarize_verification`. Bounded observations for routing, without changing asset admission policy. |
| [metacognitive_gating_manager.py](metacognitive_gating_manager.py) | `MetacognitiveGatingManager` |
| [model_trace_review.py](model_trace_review.py) | `model_trace_conflicts`. Conservative, source-checkable observations for Model closure review. |
| [observability.py](observability.py) | `build_decision_record`, `decision_metrics`. Serializable metacognitive decisions, separate from routing policy. |
| [principle_review.py](principle_review.py) | `PrincipleReviewError`, `build_principle_review_sources`, `principle_review_schema`, `validate_principle_reviews`. Source-bound Principle inspection that separates exposure and task success from utility. |
| [principle_support.py](principle_support.py) | `build_principle_support`, `sample_with_principle_support`. Deployment-only Experience exposure prerequisites for Principle diagnosis. |
| [random_budget.py](random_budget.py) | `RandomBudgetSchedule`. Seeded, outcome-independent routing with exact row and module budgets. |
| [review_contract.py](review_contract.py) | `UncertainReviewError`, `InconsistentReviewError`, `model_failed_task_checklist`, `tool_operation_candidates`, `review_schema`, `validate_review_assessment`. Checkable review outputs and bounded counterevidence. |
| [structured_routing.py](structured_routing.py) | `MetacognitiveDiagnosisError`, `EvidenceReferenceError`, `NonexistentProseReferenceError`, `evidence_repair_context`, `evidence_patch_schema`, `apply_evidence_patch`. Stable source references and independently recoverable structured routes. |
| [symbolic_evidence.py](symbolic_evidence.py) | `summarize_window_exposure`, `build_symbolic_evidence`. Read-only Symbolic delivery evidence for Metacognitive Gating prompts. |
| [symbolic_inspection.py](symbolic_inspection.py) | `SymbolicInspectionError`, `paired_action_indices`, `experience_review_candidates`, `experience_inspection_schema`, `tool_inspection_schema`, `validate_symbolic_inspections`. Bounded symbolic candidate inspection grounded only in deployment evidence. |
| [trajectory_abstraction.py](trajectory_abstraction.py) | `clean`, `clip`, `call_name`, `feedback_status`, `documentation_output`, `extract_trace_facts`. Deterministic deployment evidence, extracted before presentation compaction. |
