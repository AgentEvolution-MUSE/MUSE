[English](quick_start.md) | [简体中文](quick_start.zh-CN.md)

# 快速开始

通过 `bash install.sh` 安装锁定版本的依赖，该脚本同时准备独立的 AppWorld 环境。随后激活策略环境 `conda activate qwen35`。

## 路径与模型

```bash
export MUSE_MODEL_ROOT=/path/to/models
export MUSE_OUTPUT_ROOT=/path/to/outputs
bash download_model.sh
```

默认路径为 `<repository>/models` 与 `<repository>/outputs`。如需运行 27B 符号对比实验，请执行 `bash download_model.sh Qwen/Qwen3.5-27B`。启动实验时请保持上述环境变量有效。环境服务会自动在 PATH 中查找 Conda，仅在需要显式指定脚本路径时设置 `env.conda_activate_path`。通过 `SWANLAB_API_KEY` 或 `WANDB_API_KEY` 提供跟踪器凭据，并配置自己的工作空间。

## 选择并检查实验配置

从[配置清单](../../config/README.zh-CN.md)中选择配置文件。主实验配置位于 `config/appworld/qwen35_9b/`，27B 符号对比配置位于 `config/appworld/qwen35_27b/`。运行前请根据当前主机核对 GPU 分配与服务端口。

```bash
python launch.py --config config/muse.yaml --check-config
bash launch.sh --config config/muse.yaml --dry-run
bash launch.sh --config config/muse.yaml --foreground
```

`--check-config` 校验 YAML、运行时别名以及环境启动脚本路径。`--dry-run` 展示 Shell 启动参数。两者均不启动推理、训练或环境服务。带 `--foreground` 的命令以前台模式启动实验，省略 `--foreground` 则以后台模式运行，`--no-conda` 表示直接采用当前 Python 环境。

## 检查运行结果

运行记录写入 `${MUSE_OUTPUT_ROOT}/records/<run_id>_MUSE/`，检查点保存在 `${MUSE_OUTPUT_ROOT}/checkpoints/`。可检查其中的评估 JSON、元认知决策、符号验证、监督生成以及全局最优记录。环境启动日志位于仓库根目录下的 `DebugLogs/appworld_boot_<port>.log`。

如需运行基线评估，请选择 `config/appworld/qwen35_9b/base_model.yaml`。如需运行完整 MUSE，请保留上述元认知配置。尽管在论文中完整 MUSE 与仅使用 oracle 任务的联合配置 `components/muse_joint.yaml` 均达到 54.76% Best SR，两者的补充监督与组件路由配置仍存在差异。

更多细节请参阅[配置指南](configuration.zh-CN.md)、[启动器指南](../launcher.zh-CN.md)与[子系统指南](../index.zh-CN.md)。
