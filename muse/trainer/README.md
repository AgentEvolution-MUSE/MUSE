[English](README.md) | [简体中文](README.zh-CN.md)

# Legacy trainer imports

New implementations and documentation live in [model_weight_trainer](../model_weight_trainer/README.md). This namespace preserves old `muse.trainer` imports. New YAML specifies `model_weight_trainer.type: base`, while legacy registry category `trainer` and built-in name `qwen35` resolve to the canonical implementation.

`__init__.py` forwards package exports and module discovery. Do not add new implementations here.
