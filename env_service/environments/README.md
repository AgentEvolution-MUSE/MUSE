[English](README.md) | [简体中文](README.zh-CN.md)

# Benchmark implementations

Contain AppWorld, BFCL and Multi-Hop Reasoning adapters with distinct actions, tasks, setup and evaluation.

## Interfaces and ownership

Each child implements BaseEnv and provides setup instructions. The loader prefers registered names while preserving conventional modules.

## Configuration

Select env.type with matching launcher/Conda configuration. Read the child guide for dependencies/data. Paper presets are under config/appworld.

## How to extend

Register an external module to add environments without editing this directory. Verify basic lifecycle and interaction before implementing optional MUSE tool/SG adaptation.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Verify per-component compatibility when enabling evolution in an additional environment, and record dataset versions, split IDs and evaluator semantics. Additional environment examples serve as integration entry points.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |

## Submodules

- [appworld](appworld/README.md)
- [bfcl](bfcl/README.md)
- [multi_hop_reasoning](multi_hop_reasoning/README.md)
