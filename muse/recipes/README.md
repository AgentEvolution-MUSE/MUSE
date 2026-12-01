[English](README.md) | [简体中文](README.zh-CN.md)

# Algorithm recipes

Define evolution policy over engine services. MUSERecipe retains the paper scheduling, evaluation and checkpoint arbitration.

## Interfaces and ownership

A recipe factory takes no arguments and returns an object implementing evolve(engine). The built-in engine calls it once in evolution_once mode and at each online trigger, while evaluation mode skips it.

## Configuration

Register under recipe, import the module through plugins and select engine.recipe. Read experiment parameters from engine.config.

## How to extend

Copy examples/single_pass_recipe.py and invoke engine.evolve_component for symbolic updates. Evaluate through run_full_evaluation, advance evolution counters, record last_evolve_iteration and reset the trigger window after a successful round. Register a new recipe name when changing acceptance or stage order.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

The reference policy invokes additional internal services and serves as a concrete implementation. Keep it unchanged for paper reproduction. Test repeated invocation and failure paths so artifacts do not overwrite previous rounds. Weight-changing recipes must own training transitions and durable checkpoint publication.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Evolution recipes: algorithm policy over the existing engine services. |
| [muse.py](muse.py) | `should_request_supervision_refresh`, `MUSERecipe`. The reference MUSE policy, preserving stage ordering and checkpoint arbitration. |
