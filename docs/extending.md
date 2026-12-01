[English](extending.md) | [简体中文](extending.zh-CN.md)

# Developing evolution algorithms with MUSE

MUSE is a research prototype for building agent evolution algorithms. Its default `muse` recipe retains the paper implementation. Extension examples live outside the paper preset directories and are not claims of reproduced benchmark results.

## Table of Contents

- [First run](#first-run)
- [Configuration inheritance](#configuration-inheritance)
- [Replace an algorithm](#replace-an-algorithm)
- [Replace a component](#replace-a-component)
- [Runtime boundaries](#runtime-boundaries)
- [Compatibility checks](#compatibility-checks)
- [Public recipe service](#public-recipe-service)
- [External environment packages](#external-environment-packages)
- [Module guides](#module-guides)

## First run

Install the main runtime with `bash install.sh`. The installer reads `requirements.txt` relative to the repository, including when invoked from another working directory. Set `MUSE_MODEL_ROOT` to your downloaded model directory, then select a configuration:

```bash
python launch.py --config config/appworld/qwen35_9b/base_model.yaml --check-config
python launch.py --config config/appworld/qwen35_9b/base_model.yaml
```

BFCL and Multi-Hop Reasoning require separate environment installations:

- [BFCL setup](../env_service/environments/bfcl/README.md)
- [Multi-Hop Reasoning setup](../env_service/environments/multi_hop_reasoning/README.md)

Their `evaluation.yaml` examples limit the initial evaluation to 16 tasks, and Multi-Hop Reasoning retrieval defaults to CPU. These presets serve as interactive environment entry points. Default tool mining and synthetic-task generation require dedicated adapters and fail preflight. A registered replacement toolset Evolver may own another environment implementation, but must also provide compatible state, validation and execution behavior.

## Configuration inheritance

Existing standalone YAML files remain valid. New examples may specify `extends` with a filename or an ordered list of filenames relative to the containing YAML. Mappings merge recursively, while scalars, lists and null replace their inherited values. Inheritance cycles fail before startup. Runtime/model paths still resolve from the repository as before. Inspect `resolved_config.json` in the run directory to see the final settings before evolution changes checkpoint paths.

`--check-config` validates inheritance, shared runtime aliases and the engine registration. For the built-in engine it also validates selected service names, action formats and the local environment launch script. Custom engines own their configuration dialect without requiring a local service, though an explicitly supplied launch script is still checked. It does not load models, install dependencies, test CUDA or contact environment services. Plugin modules listed in YAML are trusted Python code and are imported during validation.

## Replace an algorithm

Copy [the single-pass example](../examples/single_pass_recipe.py). Its recipe runs enabled symbolic components once and then evaluates, advancing the evolution counter and resetting the online trigger window after success. It relies on the existing rollout and component implementations. Select it without editing the engine:

```yaml
extends: ../appworld/qwen35_9b/components/experience.yaml
plugins: [examples.single_pass_recipe]
engine:
  recipe: single_pass
  evolve_model: false
training:
  weight_sync_mode: checkpoint
```

A recipe is a factory returning an object with `evolve(engine)`. In `evolution_once` mode it runs once. In `online` mode the existing metacognitive trigger invokes it, while `evaluation` mode only evaluates. The default policy is in `muse/recipes/muse.py`, preserving its component order, supervision scheduling, promotion and rollback. For a different online trigger or full lifecycle, register an `engine` factory instead. The recipe extension boundary operates over the existing engine services and Agent contract.

## Replace a component

```python
from muse.plugins import register
from muse.evolvers.experience_evolver import ExperienceEvolver

@register("evolver", "my_experience")
class MyExperienceEvolver(ExperienceEvolver):
    async def evolve(self, rollout_results, context):
        # Replace candidate generation/verification here, keeping the result contract.
        return await super().evolve(rollout_results, context)
```

Import that module through `plugins`, then select `engine.evolvers: {experience: my_experience}`. The existing resource and result contracts live in `muse/evolvers/base.py`. Preserve snapshots and result metadata when modifying candidate acceptance. The `model_weight` slot receives `ModelWeightEvolverResources` and follows its separate `evolve` signature.

Available registry categories are `engine`, `recipe`, `agent`, `model_weight_trainer`, `experience`, `principle`, `toolset`, `metacognitive_gating`, `supervision_generator`, `rollout_manager` and `evolver`. See [the optional component guide](README.md) for factory signatures, state contracts and explicit activation. Legacy trainer imports and selections remain compatibility aliases.

## Runtime boundaries

Evaluation and symbolic-only evolution skip the MUSE model weight trainer and collator. Memory-shared inference operates through `SharedModelRuntimeState` with the existing VERL worker backend and hardware settings. The backend still needs actor/optimizer infrastructure, while MUSE reward and replay services are absent. The default Agent requires the GPU inference stack, and registered replacements must implement the contracts consumed by the selected engine.

`agent.action_format: python` retains AppWorld execution exactly. `agent.action_format: text` passes tool-call and answer tags to BFCL/Multi-Hop Reasoning after removing thinking content. `env.params` supplies request defaults for task listing, creation and evaluation, with per-request parameters taking precedence. The service loads environments by their registered names, including `multi_hop_reasoning`.

## Compatibility checks

```bash
python launch.py --config config/examples/single_pass.yaml --check-config
```

Run `--check-config` and focused local verification checks for new plugins or presets, and compare active configuration values before and after changes.

Numerical reproduction requires matching data, checkpoints, seeds and dependencies during full server runs, with the default launch seed set to 24. The [repository-local development skill](../skills/muse-development/SKILL.md) guides implementation of new strategies.

## Public recipe service

Call `engine.evolve_component("experience")`, `engine.evolve_component("principle")` or `engine.evolve_component("toolset")` to reuse exploration, immutable run context and verification logging. The default adopts the existing per-component rollout budget, or pass `rollout_num=4` to choose an explicit positive budget. Model-weight updates retain their separate Trainer/runtime lifecycle and cannot be routed through this symbolic helper.

## External environment packages

Register a BaseEnv subclass in an importable package, set `env.custom_envs.ENV_SERVICE_PLUGINS` to its module name, and provide a matching launcher. The loader imports these trusted modules in the service and in Ray worker processes before looking up the environment. Indirect subclasses are supported, and different classes cannot silently overwrite the same registered name. See [the environment developer guide](../env_service/README.md).

## Module guides

Start with [the package map](../muse/README.md), [environment services](../env_service/README.md), [examples](../examples/README.md) or [asset preparation](../scripts/README.md). Every code directory has a README with ownership, entry points, configuration, extension instructions, invariants and a linked source inventory. Internal helpers are not automatically supported plugin interfaces.
