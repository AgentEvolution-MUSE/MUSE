[English](index.md) | [简体中文](index.zh-CN.md)

# MUSE Documentation

MUSE (Metacognitive Unison Self-Evolution) is a prototype targeting Stage-4 capabilities in the Five-Stage Evolutionary Spectrum. This documentation explains how to install and run the framework, configure an experiment, and connect its implementation to metacognitive gating, interaction-grounded self-supervision, and coordinated component evolution.

For the research motivation, Agent Evolution Spectrum, architecture figure, and headline results, begin with the [repository README](../README.md). For Python package boundaries and public entry points, see the [package guide](../muse/README.md).

## Start Here

- [Installation](tutorial/install.md): prepare the reference CUDA 12.8 and Python 3.11 environment.
- [Quick Start](tutorial/quick_start.md): configure models and launch a canonical experiment.
- [Configuration](tutorial/configuration.md): understand the YAML hierarchy and component switches.
- [Launcher](launcher.md): learn the exact lifecycle driven by `launch.py`.

## Framework Guidelines

The guidelines follow the six-component evolutionary strategy of MUSE while grouping code that changes and operates together.

| Guide | Main implementation areas | Paper role |
| --- | --- | --- |
| [Evolution Control](guidelines/evolution_control.md) | `core`, `evolvers`, `metacognitive_gating` | Gating `Gamma`, scope `C`, objective `O`, and boundary `B` |
| [Supervision Generator](guidelines/supervision_generator.md) | `supervision_generator` | Interaction-grounded supervision `Delta` |
| [Symbolic Assets](guidelines/symbolic_assets.md) | `experience`, `general_principles`, `functional_toolset` | Inner-component symbolic refinement |
| [Symbolic Integration](guidelines/symbolic_integration.md) | `symbolic_integration` | Inter-component synchronization and delivery |
| [Rollout and Environment](guidelines/rollout_and_environment.md) | `agents`, `rollout_manager`, `rollout_runtime`, `env_manager`, `env_service` | Agent-environment interaction and evidence collection |
| [Model Evolution](guidelines/model_evolution.md) | `model_weight_trainer`, `ModelWeightEvolver` | Parametric refinement and replay-based retention |

## Documentation Conventions

Each guideline describes:

1. The responsibility of the subsystem.
2. Its primary code entry points.
3. The runtime data flow.
4. The relevant YAML sections.
5. Generated artifacts and observability.
6. Extension and debugging boundaries.

The paper defines the conceptual framework. The current source code remains authoritative for executable behavior, configuration names, and artifact layout.
