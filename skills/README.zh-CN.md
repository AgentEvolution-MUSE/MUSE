[English](README.md) | [简体中文](README.zh-CN.md)

# 仓库开发skills

[muse-development skill](muse-development/SKILL.md)帮助AI编程助手利用MUSE已有扩展点实现新的进化策略，覆盖扩展边界选择、可选组件、共享推理、环境限制、本地验证和双语文档。

该skill随当前仓库分发。支持自动发现的客户端可直接加载 `skills/`，显式指定文件路径也可在任意客户端中生效。

可在MUSE仓库中使用以下提示：

```text
Read skills/muse-development/SKILL.md and follow it for this task.
Read docs/README.md, then inspect the current Git status and relevant code.
Implement the evolution strategy described in my next message.
Preserve the reference paper implementation and validate changes with --check-config and focused local checks.
```

如果客户端已经注册该skill，也可通过 `$muse-development` 名称调用。该包包含 `SKILL.md`、`agents/openai.yaml` 中的界面元数据，以及专门的 `references/extension-contracts.md`。其中路径可移植，助手可直接定位当前MUSE仓库，支持跨环境迁移。

该skill用于协助完成开发者提出的具体实现任务，研究方法选择、实验执行与Git操作均由开发者明确指令控制。
