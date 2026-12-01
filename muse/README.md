[English](README.md) | [简体中文](README.zh-CN.md)

# MUSE package and extension architecture

Compose agent evolution algorithms from existing Agent, rollout, environment and training services. The reference MUSE policy is a built-in recipe, so developing another policy leaves it untouched.

## Interfaces and ownership

Import load_engine and load_agent from the package root. plugins.register accepts a factory or a lazy module:attribute target. config_loader resolves YAML inheritance, and configuration expands runtime aliases. type_contracts contains lightweight typing aliases designed as permissive static hints.

## Configuration

Import trusted modules through plugins. Select factories with engine.engine_type, engine.recipe, agent.agent_type, model_weight_trainer.type, metacognitive_gating.type, supervision_generator.type, engine.rollout_manager and engine.evolvers. Existing aliases and standalone paper YAMLs remain supported. extends paths are relative to their YAML, while model and output paths resolve from the repository.

## How to extend

Choose the narrowest boundary: an Evolver for candidate logic, a recipe for update ordering, a rollout manager for interaction semantics, or an engine for a different lifecycle. Custom engines own their configuration dialect, while subclasses invoking the MUSE constructor must satisfy validate_muse_config. See examples/single_pass_recipe.py for an executable recipe.

See the [extension guide](../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Keep plugin discovery runnable without CUDA. Duplicate names raise errors. Registered plugins must implement the consumer contracts documented below. Compare active paper settings and the reference recipe when making changes. Numerical reproduction requires server experiments beyond configuration checks.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Public MUSE package exports. |
| [assembly.py](assembly.py) | `requires_trainer`, `LazyComponents`. Small assembly helpers shared by the launcher and MUSE engine. |
| [config_loader.py](config_loader.py) | `merge_config`, `load_config`. Optional YAML inheritance with explicit replacement and cycle detection. |
| [configuration.py](configuration.py) | `get_model_runtime_config`, `normalize_model_runtime_config`. Canonical MUSE model-runtime configuration and legacy compatibility. |
| [optional_components.py](optional_components.py) | `component_enabled`, `load_symbolic_stores`, `SymbolicEmbedding`. Explicit optional component assembly, empty lifecycle adapters and shared retrieval embeddings. |
| [paths.py](paths.py) | `resolve_config_paths`, `environment_launch_script`, `environment_launch_command`, `output_path`. Resolve installation paths without changing experiment settings. |
| [plugins.py](plugins.py) | `ComponentRegistry`, `register`, `load_plugins`. Public, lazy component registration. Importing this module needs no GPU stack. |
| [type_contracts.py](type_contracts.py) | `ExperienceRecord`, `PrincipleRecord`, `LoggerLike`, `ProgressBarLike`, `InferenceBridge`. Dependency-light type aliases for MUSE framework boundaries. |
| [validation.py](validation.py) | `validate_config`, `validate_muse_config`. Validate framework selection separately from the built-in MUSE engine contract. |

## Submodules

- [agents](agents/README.md)
- [core](core/README.md)
- [env_manager](env_manager/README.md)
- [evolvers](evolvers/README.md)
- [experience](experience/README.md)
- [functional_toolset](functional_toolset/README.md)
- [general_principles](general_principles/README.md)
- [legacy](legacy/README.md)
- [metacognitive_gating](metacognitive_gating/README.md)
- [recipes](recipes/README.md)
- [rollout_manager](rollout_manager/README.md)
- [rollout_runtime](rollout_runtime/README.md)
- [supervision_generator](supervision_generator/README.md)
- [symbolic_integration](symbolic_integration/README.md)
- [tracker](tracker/README.md)
- [model_weight_trainer](model_weight_trainer/README.md)
- [utils](utils/README.md)

See [the optional module guide](../docs/README.md) for component selection, factory signatures and state contracts.
