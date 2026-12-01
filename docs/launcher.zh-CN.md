[English](launcher.md) | [简体中文](launcher.zh-CN.md)

# 启动器指南

`launch.py` 是 MUSE 实验的标准入口。它接收单份实验配置文件，并将运行时构建委托给 `muse` 包执行。

## 目录

- [基本用法](#基本用法)
- [启动流程](#启动流程)
- [后台运行](#后台运行)
- [Shell 启动器与集群作业](#shell-启动器与集群作业)
- [关闭与恢复](#关闭与恢复)
- [常见故障](#常见故障)

## 基本用法

```bash
python launch.py --config config/muse.yaml
```

默认配置为 `config/muse.yaml`（独立的完整 MUSE 配置）。`--check-config` 在不导入 GPU 运行时模块的前提下校验配置。进行可复现实验时应显式传递 `--config`。

## 启动流程

启动器按以下顺序执行：

1. 加载 YAML，展开安装路径变量并校验运行时别名。
2. 在常规执行模式下切换至仓库根目录并配置日志输出。
3. 为 Python、NumPy 与 PyTorch 设置随机种子 24，并配置确定性 cuDNN 行为。
4. 读取 `engine.engine_type`，默认值为 `evolution`。
5. 调用 `muse.load_engine(config, type=engine_type)`。
6. 执行 `engine.run()`。
7. 在 `finally` 块中调用 `engine.close()`（当该方法存在时）。

`--check-config` 完成第 1 步并检查环境启动脚本后即退出，不初始化运行时，将模型可用性与 GPU 执行留待后续运行环节检查。

当前支持的两个 engine 别名均构建 `MUSEEvolutionEngine`。新增启动行为应封装在包接口之后，避免直接堆积到 `launch.py` 中。

## 后台运行

```bash
mkdir -p RunningLogs
nohup python launch.py \
  --config config/muse.yaml \
  > RunningLogs/muse.log 2>&1 &
```

通过环境变量提供实验跟踪凭据：

```bash
export SWANLAB_API_KEY="..."
export WANDB_API_KEY="..."
```

请勿在共享 YAML 配置或启动脚本中保存 API 密钥。

## Shell 启动器与集群作业

[`launch.sh`](../launch.sh) 为本地运行与调度器作业提供可选的 Shell 入口。它会激活 Conda 环境（除非传入 `--no-conda`），在 `CONDA_PREFIX` 下存在 CUDA stub 路径时自动导出，配置 `FLASHINFER_JIT_DIR`、`RAY_TMPDIR`、`NCCL_DEBUG`、`NCCL_P2P_DISABLE` 与 `TOKENIZERS_PARALLELISM`（以上均可通过环境变量覆盖，并支持设置 `MUSE_CLEAR_FLASHINFER_CACHE=1` 在启动前清理 FlashInfer JIT 缓存），默认在 `DebugLogs` 下生成带时间戳的日志文件。

```bash
bash launch.sh --config config/muse.yaml --cuda-devices 0,1,2,3 --dry-run
bash launch.sh --config config/muse.yaml --cuda-devices 0,1,2,3
```

在各自的作业脚本与所选 YAML 中检查并配置以下项目：

- 账户、队列与运行时长设置。
- Conda 激活路径。
- 模型与缓存路径。
- 环境服务端口。
- 可见 GPU 分配。
- 日志与运行记录目录。

为并发实验分配互不冲突的服务端口，并使 CUDA 可见卡号与所选配置中的 GPU 资源分配一致。

## 关闭与恢复

`engine.close()` 在正常结束或发生异常时释放框架持有的资源。调度器强行终止仍可能中断清理流程，因此在重启失败作业前请检查环境启动日志以及残留的 Ray 或 vLLM 进程。

常用排查命令包括：

```bash
qstat
lsof -i :9544
ps -ef | grep -E "appworld|ray|vllm" | grep -v grep
```

请按当前活动 YAML 中实际配置的端口进行检查，避免直接假设为 `9544`。

## 常见故障

- **环境启动超时**：查看 `DebugLogs/appworld_boot_<port>.log`，然后核对 Conda 激活路径与 Ray 启动状态。
- **模型路径错误**：确认 `model_runtime`、`experience` 与符号一致性配置中的每一项模型路径在计算节点上均真实存在。
- **CUDA 或 vLLM 初始化报错**：对照 `install.sh` 锁定的版本检查当前激活环境。
- **未选中任何进化路径**：检查 `engine.evolve_*` 开关、子系统启用状态以及元认知路由记录。
- **实验跟踪登录阻塞启动**：通过环境变量配置 API 密钥，或在配置中关闭跟踪器。

完整首次运行步骤见[快速开始](tutorial/quick_start.zh-CN.md)，配置语义详见[配置指南](tutorial/configuration.zh-CN.md)。
