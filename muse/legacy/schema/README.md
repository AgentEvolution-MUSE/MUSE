[English](README.md) | [简体中文](README.zh-CN.md)

# Task and trajectory schemas

Define shared task metadata and trajectory/sample records for Agents, rollout, supervision and training.

## Interfaces and ownership

Task carries task_id, env_type, query, ground_truth, evaluator and metadata, and TaskObjective wraps proposals. Inspect trajectory.py before adding message/sample fields.

## Configuration

This directory defines shared data contracts. Store environment and source provenance explicitly as structured fields.

## How to extend

Prefer optional fields with defaults for backward compatibility. Required changes must update serialization, collation and all consumers together. Keep generated IDs distinct from source task IDs.

See the [extension guide](../../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Round-trip old/new records through Pydantic and JSON. Avoid shared mutable defaults. Preserve task-to-trajectory and step-to-token alignment.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |
| [task.py](task.py) | `Task`, `TaskObjective` |
| [trajectory.py](trajectory.py) | `Reward`, `Trajectory`, `Sample` |
