[English](README.md) | [简体中文](README.zh-CN.md)

# Algorithm extension examples

Provide small executable plugins for developing new evolution algorithms without editing the paper recipe.

## Interfaces and ownership

SinglePassRecipe.evolve invokes enabled symbolic components through engine.evolve_component, evaluates, advances counters and resets the online trigger window.

## Configuration

config/examples/single_pass.yaml imports examples.single_pass_recipe and selects single_pass. It disables weight updates and runs checkpoint-mode standalone inference.

## How to extend

Copy the module, register a new name and create a separate YAML. Factories take no arguments and read engine.config inside evolve. Define failure and repeated-invocation semantics explicitly.

See the [extension guide](../docs/extending.md) for registration and YAML examples.

## Invariants and validation

This example demonstrates a custom scheduling policy under a dedicated registry name while keeping built-in registry names unchanged. Test two consecutive invocations for counter reset, window reset, and artifact identity before running on a server.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [single_pass_recipe.py](single_pass_recipe.py) | `SinglePassRecipe`. Example plugin: run each enabled symbolic component once, then evaluate. |
