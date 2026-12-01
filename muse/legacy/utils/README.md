[English](README.md) | [简体中文](README.zh-CN.md)

# Legacy numerical helpers

Provide numerical helpers retained by existing callers.

## Interfaces and ownership

Inspect compute_madness.py exports and their callers before reuse, as these are internal helpers.

## Configuration

The caller supplies numerical inputs without a dedicated configuration section.

## How to extend

Reuse a helper only when its mathematical semantics match the target scenario. Otherwise add a distinct function and wire its consumer explicitly.

See the [extension guide](../../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Test empty/zero inputs, shapes, finite values and numerical tolerance. Do not silently change a statistic reported by paper experiments.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |
| [compute_madness.py](compute_madness.py) | `build_pattern`, `has_non_ascii`, `has_repeat`, `repetition_penalty_reward_scalar`, `repetition_penalty_reward_scalar_debug`. Utilities for detecting abnormal model output - Non-ASCII characters - Repeated characters - Special error markers |
