[English](evolution_control.md) | [简体中文](evolution_control.zh-CN.md)

# Evolution Control

This guide explains how MUSE decides when evolution should run, which components should change, and whether a candidate state should replace the current global best.

## Responsibilities

Evolution control spans two cooperating layers:

- **Metacognitive gating** converts recent capability evidence into a structured routing plan.
- **Evolution orchestration** executes routed components, evaluates the result, and applies a global-best decision.

Key files:

- `muse/metacognitive_gating/metacognitive_gating_manager.py`
- `muse/core/evolution_engine.py`
- `muse/core/global_best_checkpoint.py`
- `muse/evolvers/`

## Control Flow

```text
recent rollout and evaluation evidence
                |
                v
      metacognitive diagnosis
                |
                v
 structured component routing plan
                |
                v
 routed symbolic and model evolution
                |
                v
        full evaluation metrics
                |
                v
      PROMOTE / EXPLORE / RESTORE
                |
                v
  reroute, converge, or stop the session
```

### Evidence window

`MetacognitiveGatingManager` maintains a sliding window of deployment or evaluation outcomes. This longitudinal evidence informs activation decisions and characterizes capability gaps.

The router emits four explicit decisions:

```text
evolve_experience
evolve_principle
evolve_toolset
evolve_model
```

The output is validated before execution. Principle evolution requires evidence from more than one task because a general rule should not be inferred from a single isolated case.

### Effective routing

The diagnosed route is constrained by components enabled under `engine`. With normal routing, a component runs only when it is both configured and selected by the diagnosis. With `force_enabled_routes`, configured components execute directly for controlled ablations.

Disabling metacognitive gating does not implicitly enable every component. The engine falls back to the explicit component flags in the experiment profile.

The paper compares metacognitive, random, and Always-on routing while retaining model updates and supplementary supervision in each round. Random routing matches the per-round symbolic activation budget and aggregate component counts. See [`config/appworld/qwen35_9b/gating/random_gating.yaml`](../../config/appworld/qwen35_9b/gating/random_gating.yaml) for the released schedule.

### Routed evolution

`MUSEEvolutionEngine._evolve()` invokes the selected component evolvers. Symbolic components follow the common evolver lifecycle, while model-weight evolution follows its own resource contract because it owns trainer and checkpoint transitions.

Supervision generation runs only when a selected consumer needs a synthetic task pool. It is an orchestration service, not another routed symbolic asset.

### Global-best arbitration

After routed updates, MUSE performs full evaluation and compares the candidate with the permanent global-best checkpoint.

| Decision | Meaning |
| --- | --- |
| `PROMOTE` | The candidate improves the accepted objective and becomes the new global best. |
| `EXPLORE` | Eligible symbolic progress may be retained, while model runtime state is restored when required. |
| `RESTORE` | The candidate is rejected and accepted agent/trainer state is restored. |

A promoted model can request a future supervision-pool refresh because its capability frontier has changed.

The reported Final SR describes the last evaluated candidate. Global-best restoration selects the configuration retained for deployment, so inspect candidate evaluation records separately from recovery decisions.

### Rerouting and termination

Fresh evaluation results return to the gating manager before the next attempt. The session stops when there is no effective route, convergence is detected, degradation tolerance is exceeded, or the attempt limit is reached.

## Configuration

```yaml
metacognitive_gating:
  enabled: true
  window_size: 32
  pseudo_init_size: 32
  threshold: 0.6
  delta_threshold: 0.01
  degradation_threshold: -0.02
  degradation_tolerance_time: 3
  force_enabled_routes: false

engine:
  evolve_experience: true
  evolve_principle: true
  evolve_toolset: true
  evolve_model: true
```

Set `force_enabled_routes` for controlled ablations that activate every configured route. Keep the four `engine` evolution flags aligned with the intended experiment and subsystem enable settings.

## Artifacts and Debugging

Inspect the serialized configuration, metacognitive evidence, routing records, per-evolver verification artifacts, full-evaluation outputs, and global-best decisions.

If evolution exits immediately, verify that at least one effective route is enabled. If candidates repeatedly enter `RESTORE`, inspect component verification before loosening global-best thresholds.

## Extension Boundary

Add a proposal-and-verification symbolic component as a `ComponentEvolver`. Keep candidate generation, verification, persistence, and rollback inside that component. The engine should only coordinate lifecycle and arbitration.

