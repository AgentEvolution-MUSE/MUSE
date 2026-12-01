[English](supervision_generator.md) | [简体中文](supervision_generator.zh-CN.md)

# Supervision Generator

The Supervision Generator converts environment-grounded interaction evidence into a validated synthetic task pool without requiring a stronger teacher model.

In the paper, the supervision generator $\Delta$ covers supplementary tasks,
outcome rewards for synthetic tasks, and prefix-potential supervision for
both oracle and synthetic tasks. Oracle tasks retain their environment-provided
outcome metrics. In the code, task construction and synthetic outcome scoring
reside in `muse/supervision_generator`, while prefix-potential scoring resides
in `muse/model_weight_trainer/potential_step_reward_calculator.py`.

## Responsibilities

The subsystem lives under `muse/supervision_generator/`. Its main entry point is `SupervisionGenerationManager`.

It coordinates:

- environment-profile-guided exploration.
- trajectory summarization into candidate tasks.
- structural and semantic validation.
- free and guided capability measurement.
- task selection, rotation, and retirement.
- persistent soft-pool maintenance.

Synthetic tasks supply interaction objectives and reward evidence for downstream symbolic and parametric refinement. The engine invokes this service when a selected refinement component requires the synthetic pool.

## Generation Flow

```text
seed tasks + environment profile
              |
              v
 grounded exploration trajectories
              |
              v
 candidate task summarization
              |
              v
 canonicalization and static checks
              |
              v
 replay/reference semantic validation
              |
              v
 free and guided rollout scoring
              |
              v
 frontier-aware selection and pool update
```

### Exploration

The explorer receives seed tasks, an environment profile, and coverage targets. It invokes the same agent inference interface as the rest of MUSE. Configuration controls seed sampling, exploration repetitions, temperature, and interaction limits.

The environment profile guides exploration before task synthesis. It describes available applications, operation families, entity structure, and composition constraints.

Trajectories with no meaningful agent steps are rejected before summarization.

### Summarization

The summarizer converts compacted exploration evidence into task candidates. Queries and references must remain grounded in observed APIs and execution evidence. The pipeline avoids passing an unbounded raw trajectory to the model.

Structured stages apply deterministic decoding and explicit output contracts to separate model reasoning from machine-readable results.

### Canonicalization and validation

Candidates pass through contract validation, canonical identity generation, static checks, replay alignment, reference validation, and environment-aware semantic checks. Failed rewrites or strict validation failures are rejected instead of falling back to an unverified reference.

Environment reward alone is not sufficient evidence. Query intent, replay behavior, and rewritten reference must agree.

### Capability scoring

The current model is measured under two conditions:

- **free score**: performance without the candidate reference.
- **guided score**: performance with validated guidance.

Their difference estimates learnability. Pool selection can combine score bands, uncertainty, diversity, source-family limits, and application-composition targets instead of merely sorting by raw gap.

The paper evaluates task quality through goal clarity, environmental feasibility, and reference alignment. Its outcome-reward audit compares full-reward assignments with human completion judgments. These audits assess the generated supervision separately from downstream task success. Experiment profiles appear in the [configuration inventory](../../config/README.md).

### Pool maintenance

Initial generation calls `generate_synthetic_tasks()`. Refreshes call `refresh_synthetic_tasks()` and may revalidate historical candidates before merging them with new candidates. Pool changes and replay cleanup are rollback-aware.

Refresh should follow a meaningful capability change, such as promotion of a new checkpoint. Static environment metadata may be reused, but task scores must be recomputed after model changes.

## Code Map

| Area | Modules |
| --- | --- |
| Exploration | `explorer.py`, `async_explorer.py`, `coverage_planner.py`, `env_profile.py` |
| Summarization | `summarizer.py`, `prompts.py`, `objective_retrieval.py` |
| Contracts | `task_contract.py`, `canonical_identity.py`, `canonicalization_pipeline.py` |
| Validation | `filter_pipeline.py`, `task_filter.py`, `environment_validation.py`, `reference_validation_pipeline.py`, `two_stage_validation.py` |
| Scoring | `outcome_judge.py`, `outcome_choice_judge.py`, `synthetic_task_scorer.py` |
| Pool lifecycle | `task_pool_selector.py`, `soft_pool_lifecycle.py`, `synthetic_rotation.py`, `mastery_tracker.py` |

## Configuration

Controls live under `supervision_generator`. The consequential groups cover exploration, summarization, validation, free/guided scoring, pool composition, refresh, and retirement.

Start from a canonical profile instead of assembling this section from defaults. Changing only the final acceptance threshold may simply move a bottleneck to another stage.

## Artifacts and Debugging

The run directory records pre-filter candidates, accepted tasks, validation outcomes, funnel counts, pool-selection diagnostics, and refresh decisions. When few tasks survive, find the first stage with a large drop before tuning parameters.

Common failure classes include unsupported APIs, query/replay divergence, invalid references, unstable guided execution, candidates outside the learning frontier, and diversity filtering.

## Extension Boundary

Keep benchmark-specific knowledge behind environment profiles, adapters, and validators. Generic scoring and pool selection should operate on shared task contracts so the framework remains portable beyond AppWorld.

