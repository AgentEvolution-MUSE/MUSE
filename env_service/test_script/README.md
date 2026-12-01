[English](README.md) | [简体中文](README.zh-CN.md)

# Environment integration checks

Contain service-facing integration scripts for installed environments.

## Interfaces and ownership

Inspect test_appworld.py service address, asset expectations and requests before executing it.

## Configuration

These scripts require a live environment service and local benchmark assets.

## How to extend

Add focused integration checks with explicit prerequisites, temporary instances and release in failure paths.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Do not report a script as passed without its real dependencies. Avoid shared fixed instance IDs or cleanup of other experiments.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |
| [test_appworld.py](test_appworld.py) | `main` |
