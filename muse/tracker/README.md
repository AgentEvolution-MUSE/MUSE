[English](README.md) | [简体中文](README.zh-CN.md)

# Experiment tracking

Adapt numeric/text records to external trackers while supporting local/no-op experiments.

## Interfaces and ownership

BaseTracker defines init, log, log_with_text and finish. load_tracker currently selects SwanLab/WandB or BaseTracker through a local factory.

## Configuration

tracker.type, workspace/project, and experiment labels configure tracking, and credentials can come from environment variables. Unknown tracker names fall back to a no-op tracker configured directly through the tracker section.

## How to extend

Implement BaseTracker methods and wire the factory or inject through a custom engine. Preserve payload types and optional text behavior. Keep external tracking optional unless the application explicitly requires it.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Unit tests must run against local records or mocked clients without network telemetry. Keep credentials out of examples/logs and distinguish telemetry errors from algorithm failures.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | `load_tracker` |
| [base_tracker.py](base_tracker.py) | `BaseTracker` |
| [swanlab_tracker.py](swanlab_tracker.py) | `SwanLabTracker` |
| [wandb_tracker.py](wandb_tracker.py) | `WandbTracker` |
