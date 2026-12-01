[English](README.md) | [简体中文](README.zh-CN.md)

# Shared schema and context compatibility

Contain task/trajectory schemas, context managers, and numerical helpers consumed by current code. The directory name reflects package lineage for actively maintained modules.

## Interfaces and ownership

Agents, rollout managers and training consumers depend on the child context_manager and schema packages.

## Configuration

Context settings live under context_manager, and task records carry environment and evaluator metadata.

## How to extend

Adapt consumers around existing contracts before replacing representations. A schema migration must update Agent, rollout payloads, collation and persistence together.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Do not remove modules just because they are named legacy. Preserve stored-record compatibility and test context budgets and serialization during migrations.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |

## Submodules

- [context_manager](context_manager/README.md)
- [schema](schema/README.md)
- [utils](utils/README.md)
