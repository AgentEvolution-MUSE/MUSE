[English](README.md) | [简体中文](README.zh-CN.md)

# Evolution component contracts

Own proposal, verification and application for experience, principle, toolset and model-weight updates.

## Interfaces and ownership

EvolverResources supplies agent, config, run_dir, logger, rollout_service and artifact_writer. Symbolic components implement async evolve(rollout_results, context) with EvolutionRunContext. Preserve the concrete audit payload expected by the engine. ModelWeightEvolverResources and the keyword-only model evolve signature form a separate contract.

## Configuration

engine.evolvers maps experience/principle/toolset/model_weight slots to registered evolver names. Store implementations are selected separately by experience.type, general_principles.type and functional_toolset.type, while weight training selects model_weight_trainer.type. Route switches independently enable evolution and require the corresponding enabled module section. Registering a factory does not enable a route.

## How to extend

Subclass an existing Evolver or implement its consumed contract, register under evolver and select the slot in YAML. Reuse EvolutionRolloutService and verification_scheduler for controls. A new component category requires corresponding engine, recipe and state updates beyond registering a name.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Construct components only when enabled. Logging must not initialize disabled factories. Preserve source provenance, task exclusions, candidate rejection evidence and rollback state. Test both acceptance and rejection, including snapshot restoration.

Principle evolution skips experience pruning and persistence when the experience store is disabled. Static A/B verification resolves missing task queries from discovery rollouts through `with_rollout_query` before materializing background assets. Apply the same sequence in custom symbolic Evolvers to retain the deployed context for both verification arms.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |
| [base.py](base.py) | `str_to_data_id`, `EvolutionStageResult`, `EvolverResources`, `EvolutionRunContext`, `component_rollout_requirements`, `ComponentEvolver` |
| [experience_evolver.py](experience_evolver.py) | `resolve_candidate_task`, `ExperienceEvolver` |
| [model_weight_evolver.py](model_weight_evolver.py) | `TrainingDataCollator`, `ModelWeightEvolverResources`, `ModelWeightEvolver`. Model-parameter evolution owned outside the orchestration Engine. |
| [principle_evolver.py](principle_evolver.py) | `PrincipleEvolver` |
| [rollout_service.py](rollout_service.py) | `EvolutionRolloutService` |
| [toolset_evolver.py](toolset_evolver.py) | `ToolsetEvolver` |
| [verification_scheduler.py](verification_scheduler.py) | `ControlKey`, `VerificationCase`, `PlannedVerification`, `VerificationScheduler`, `stable_asset_revision`, `share_verification_controls`. Deterministic planning for shared A/B verification controls. |
