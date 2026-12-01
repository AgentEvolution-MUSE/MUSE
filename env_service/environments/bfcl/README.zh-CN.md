[English](README.md) | [简体中文](README.zh-CN.md)

# BFCL环境

该适配器支持 `multi_turn_base` 交互流程。它接收Qwen风格的 `<tool_call>` 消息，执行BFCL函数，并使用上游评估器。它不提供MUSE专属工具挖掘或合成任务适配器。

在Linux服务器的仓库根目录执行：

```bash
bash env_service/environments/bfcl/setup.sh
python launch.py --config config/bfcl/evaluation.yaml --check-config
python launch.py --config config/bfcl/evaluation.yaml
```

安装过程创建独立的 `bfcl` Conda环境，并准备train/val ID。将 `BFCL_SOURCE_DIR` 设为现有Gorilla检出目录，将 `BFCL_REV` 设为实验使用的上游版本。已有检出保持当前版本不变。安装的SHA记录在 `bfcl_data/upstream_revision.txt`，当前验证覆盖该锁定上游版本。

对于现有资产，可通过shell变量或 `env.custom_envs` 覆盖 `BFCL_DATA_PATH`、`BFCL_SPLID_ID_PATH`（上游环境变量拼写）和 `BFCL_ANSWER_PATH`。启动器遵循这些覆盖设置，模型仍位于 `MUSE_MODEL_ROOT` 下。示例配置默认评估16个验证任务，完整运行请增大 `evaluation.max_tasks`。

可选容器可从仓库根目录构建：

```bash
docker build -f env_service/environments/bfcl/Dockerfile -t muse-bfcl .
```

为使构建可重复，请传入 `--build-arg BFCL_REV=<your-tested-commit>`。

## 开发者接口

BfclEnv接收Qwen tool_call标签，并将执行/评估委托给EnvHandler。bfcl_dataprocess准备multi_turn_base数据及train/val ID，通用test/dev别名可解析为val。

## 扩展此环境

新类别需要在独立配置下对齐预处理、函数模式、对话处理和评估器集成。固定经过测试的上游Gorilla版本。不要推断支持全部上游类别。在线评估器运行前，测试格式错误的调用、多条工具响应、终止和释放。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [bfcl_dataprocess.py](bfcl_dataprocess.py) | `bfcl_task_preprocess`。准备BFCL任务模式及确定性训练/验证划分，写入处理后的JSONL和划分ID文件。 |
| [bfcl_env.py](bfcl_env.py) | `parse_assistant_content_to_tool_calls`, `tools_schema_to_qwen_prompt`, `tool_message_to_qwen_text`, `BfclEnv`。本文件来自https://github.com/ShishirPatil/gorilla |
| [env_handler.py](env_handler.py) | `EnvHandler`, `env_step` |
