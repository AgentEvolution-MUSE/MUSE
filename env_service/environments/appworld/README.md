[English](README.md) | [简体中文](README.zh-CN.md)

# AppWorld adapter

Wrap AppWorld task instances, Python execution, evaluation and cleanup for the reference experiments.

## Interfaces and ownership

AppworldEnv implements the BaseEnv lifecycle/task listing. setup.sh and requirements.txt prepare the separate environment installation.

## Configuration

env.type=appworld and APPWORLD_ROOT locate assets. agent.action_format=python retains code extraction. config/appworld presets define experiment parameters.

## How to extend

For a changed interaction protocol, wrap/subclass the adapter under a new registry name and YAML. Preserve IDs and evaluator semantics unless explicitly changing the experiment. Keep AppWorld APIs out of generic transport.

See the [extension guide](../../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Verify enumeration, initial state, execution, completion and release against the actual AppWorld installation. Record package and data versions alongside real benchmark evaluations.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |
| [appworld_env.py](appworld_env.py) | `AppworldEnv`. This file is part of https://github.com/StonyBrookNLP/appworld |
