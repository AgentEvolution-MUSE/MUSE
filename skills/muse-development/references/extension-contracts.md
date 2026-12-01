# MUSE extension contracts

Paths below are relative to the MUSE checkout, not this reference file. Verify source when working against a newer revision. Read only the sections relevant to the requested change.

## Registration and constructors

| Category | YAML selector | Factory arguments |
| --- | --- | --- |
| `recipe` | `engine.recipe` | No arguments, returning an object with synchronous `evolve(engine)` |
| `evolver` | `engine.evolvers.experience`, `.principle`, `.toolset` | One `EvolverResources` instance |
| `evolver` | `engine.evolvers.model_weight` | One `ModelWeightEvolverResources` instance |
| `experience` | `experience.type` | `config` |
| `principle` | `general_principles.type` | `config`, `agent_async_inference_fn`, `agent_async_batch_inference_fn` |
| `toolset` | `functional_toolset.type` | `config`, `embed_model_provider`, `agent_async_inference_fn` |
| `metacognitive_gating` | `metacognitive_gating.type` | `config`, `agent` |
| `supervision_generator` | `supervision_generator.type` | keyword args `env_manager`, `env_type`, `config` |
| `model_weight_trainer` | `model_weight_trainer.type` | `config`, `agent`, `run_dir`, `tracker` |

`muse/plugins.py` owns names and duplicate rejection. Registration is lazy only when the registration module itself avoids heavy imports and supplies a string target. Do not reuse built-in names for a new algorithm. Read Agent, engine, and rollout factory entry points before replacing those services, because their contracts extend beyond a registry entry.

## Recipe versus evolver

`examples/single_pass_recipe.py` demonstrates the supported symbolic recipe lifecycle: call `engine.evolve_component(slot)`, advance `engine.evolve_iteration`, evaluate, update `last_evolve_iteration`, and reset the metacognitive window. It is an integration example, not a new scientific algorithm. Preserve or deliberately redefine these transitions for the requested strategy. Pass the canonical `evolved` keyword on `engine.run_full_evaluation`, while `evoloved` remains accepted as a backward-compatibility alias.

`engine.evolve_component(name, rollout_num=None)` supports only `experience`, `principle`, and `toolset`. It supplies exploration results and `EvolutionRunContext` to the asynchronous symbolic `evolve(rollout_results, context)` through the runtime bridge of the Agent. Do not call it with `model_weight`, add `asyncio.run` around it, or make it reenter the same runtime loop. Read `muse/evolvers/base.py` and the selected implementation for return values and verification records actually consumed by the engine, since a declared dataclass may differ from concrete return payloads.

Model-weight evolution is separate: `ModelWeightEvolver.evolve` is synchronous and takes keyword arguments `evolve_iteration`, `base_model_path`, `task_pool`, and `collect_rollouts`, returning a checkpoint path or `None`. Its resources include the trainer, collator, tracker, and runtime coordinator. Reuse its lifecycle when changing the optimizer, keeping it separate from symbolic stores.

## A configuration starting point

For a plugin at importable `my_project/strategy.py`, this fragment can be placed at `config/examples/my_strategy.yaml` after implementing and registering the `my_strategy` recipe:

```yaml
# Reuse the reference experience-only runtime and task settings.
extends: ../appworld/qwen35_9b/components/experience.yaml
# Import the trusted module that registers the new recipe.
plugins: [my_project.strategy]
engine:
  # Select the registered orchestration policy.
  recipe: my_strategy
```

The parent already enables experience evolution and disables weight evolution. This fragment does not itself implement an algorithm. Inspect the effective parent before adding another route or removing inherited settings. `plugins` is a list and is replaced, not appended, by child inheritance. For a different component algorithm, register an `evolver` and select that slot instead of replacing the whole recipe.

The existing executable registration example is:

```bash
python launch.py --config config/examples/single_pass.yaml --check-config
```

For a paper-preserving modification, compare the resolved values for active components, shared model/runtime settings, task pools, evaluation protocol, random seed, sampling budgets, and acceptance controls. A custom algorithm may adopt a separately named preset when requested, while keeping the published comparison unchanged.

## Asset and model state

The reference Agent snapshots concrete fields such as experience records/indexes, principle records/embeddings, and tool definitions/metadata. Read `muse/agents/base_agent.py`, the relevant store, and `muse/symbolic_integration/` before changing representation. Subclassing a reference store can preserve these contracts, whereas a wholly different representation needs a compatible Agent and integration layer.

`muse/optional_components.py` implements optional factories and explicit empty lifecycle adapters. Missing stores do not provide mutation methods. `muse/configuration.py` normalizes runtime aliases and projects `model_weight_trainer` settings. `muse/core/model_runtime_coordinator.py` manages worker transitions and recovery. `muse/model_weight_trainer/model_runtime_state.py` supplies shared model configuration and snapshots. These boundaries prevent auxiliary storage from owning model workers or loading disabled modules.

## Environment scope

APPWorld is the reference paper environment. BFCL and Multi-Hop Reasoning have service adapters and evaluation presets at `config/bfcl/evaluation.yaml` and `config/multi_hop_reasoning/evaluation.yaml`, with setup instructions under `env_service/environments/`.

The reference Agent applies `action_format: python` for APPWorld and `action_format: text` for BFCL/Multi-Hop Reasoning. Built-in tool mining and default (`base`) supervision generation are rejected for BFCL/Multi-Hop Reasoning because they need environment-specific adapters. Registering a custom toolset evolver or custom `supervision_generator` bypasses those default-adapter restrictions, while compatible state, execution, validation, and persistence must still be implemented and demonstrated before describing a full evolution pipeline as supported.

External environment modules load through `env.custom_envs.ENV_SERVICE_PLUGINS` in the service and worker processes. Read `env_service/README.md` for the `BaseEnv` contract and launcher requirements. External fixed-weight baselines such as Reflexion, MemP, ReasoningBank, and SkillMentor are outside the repository scope.

## Focused local verification

For a recipe, test with a fake engine that records component calls, round-counter changes, evaluation, and window reset. Check disabled routes and an exception before completion, not only registry presence. For an evolver, verify acceptance/rejection results and confirm that rejected candidates do not leak into persisted state. For a store, check missing/disabled construction, retrieval schema, revision invalidation, and snapshot recovery. For a trainer or runtime change, check ownership, phase transitions, and cleanup after a failed probe before requesting a GPU smoke run.

A successful `--check-config` verifies configuration only. Record the exact preset and command for any actual server smoke run, verifying model, data, and dependency availability on that server.
