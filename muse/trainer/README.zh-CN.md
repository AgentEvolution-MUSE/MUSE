[English](README.md) | [简体中文](README.zh-CN.md)

# 旧版trainer导入兼容层

新实现与开发文档位于[model_weight_trainer](../model_weight_trainer/README.zh-CN.md)。本命名空间保留旧的 `muse.trainer` 导入。新YAML指定 `model_weight_trainer.type: base`，旧注册类别 `trainer` 和内置名称 `qwen35` 均解析为规范实现。

`__init__.py` 转发包导出和模块查找。请勿在此新增实现。
