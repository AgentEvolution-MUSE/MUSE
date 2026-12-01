[English](install.md) | [简体中文](install.zh-CN.md)

# 安装指南

本指南说明 MUSE 配置文件所面向的参考运行环境。

## 环境要求

- Linux
- Conda
- Python 3.11
- NVIDIA GPU
- 参考安装对应 CUDA 12.8
- 满足所选模型、上下文长度、张量并行度与 rollout 并发数要求的显存容量

发布配置面向 H200 服务器。9B 配置分配 4 张训练 GPU，推理张量并行度为 2。固定权重的 27B 配置分配推理张量并行度为 4。在显存更小的设备上启动前，请先调整对应资源参数。

## 安装 Python 运行时

```bash
git clone https://github.com/AgentEvolution-MUSE/MUSE.git
cd MUSE
bash install.sh
conda activate qwen35
```

安装脚本依次执行以下步骤：

1. 创建或复用 `qwen35` Conda 环境。
2. 安装 CUDA Toolkit 12.8。
3. 安装 `requirements.txt` 中的依赖。
4. 安装 FlashAttention 与 Ring FlashAttention。
5. 安装锁定版本的 vLLM 与 veRL。
6. 安装所需版本的 Transformers。
7. 调用 AppWorld 环境安装脚本。

在采用模块管理 CUDA、网络受限或已有环境的集群上运行前，请先查阅 `install.sh`。`install.sh` 第 9 步有意在安装 `vllm==0.17.1` 之后固定安装 `transformers==5.7.0` 以支持 Qwen3.5 系列模型，因此 pip 可能会提示与 `vllm==0.17.1` 所声明的 `transformers<5` 依赖约束冲突警告，这在该参考软件栈中属于预期现象。

## 单独配置 AppWorld 环境

若跳过或需要重新执行环境安装步骤：

```bash
cd env_service/environments/appworld
bash setup.sh
cd ../../..
```

论文发布版本提供 AppWorld 适配器及其独立的环境依赖。安装脚本默认将数据部署至 `env_service/environments/appworld`，与环境启动器保持一致。如需指定其他目录，请在安装与启动前导出 `APPWORLD_ROOT`，并在所选 YAML 包含 `env.appworld_root` 时将其设为相同路径。

## 下载模型

标准 Qwen3.5-9B 配置需要策略模型与辅助检索模型。将 `MUSE_MODEL_ROOT=/path/to/models` 设为本地模型根目录后按如下命令下载，或直接运行 `bash download_model.sh` 将全部四个模型下载至配置的模型目录：

```bash
hf download Qwen/Qwen3.5-9B \
  --local-dir /path/to/models/Qwen3.5-9B

hf download Qwen/Qwen3-Embedding-0.6B \
  --local-dir /path/to/models/Qwen3-Embedding-0.6B

hf download Qwen/Qwen3-Reranker-0.6B \
  --local-dir /path/to/models/Qwen3-Reranker-0.6B

hf download cross-encoder/nli-deberta-v3-base \
  --local-dir /path/to/models/cross-encoder/nli-deberta-v3-base \
  --exclude "onnx/*"
```

NLI 模型通过 Transformers PyTorch 路径加载，当前实现无需 ONNX 导出文件。

## 验证安装环境

```bash
python -c "import torch, transformers, vllm, verl; print(torch.cuda.is_available())"
```

在 GPU 计算节点上最终输出应为 `True`。即使环境安装正确，登录节点也可能因未分配加速卡而返回 `False`。

接下来可继续阅读[快速开始](quick_start.zh-CN.md)。
