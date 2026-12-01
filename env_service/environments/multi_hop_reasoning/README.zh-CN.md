[English](README.md) | [简体中文](README.zh-CN.md)

# Multi-Hop Reasoning环境

Multi-Hop Reasoning在独立Conda环境中运行EnvService和E5/FAISS检索器，模型在主MUSE环境中运行。示例配置默认采用CPU检索以隔离模型推理显存。

## 安装与准备资产

在Linux的仓库根目录运行：

```bash
MULTI_HOP_REASONING_FAISS_BACKEND=cpu bash env_service/environments/multi_hop_reasoning/install.sh
conda run -n multi_hop_reasoning python scripts/download_multi_hop_reasoning_data.py
conda run -n multi_hop_reasoning python scripts/download_multi_hop_reasoning_retriever.py
conda run -n multi_hop_reasoning python scripts/build_multi_hop_reasoning_retriever.py --index-type flat --device cpu --batch-size 32
conda run -n multi_hop_reasoning python scripts/verify_multi_hop_reasoning_environment.py --faiss-backend cpu
```

下载内容及索引可能很大。资产位于已忽略的 `data/multi_hop_reasoning` 目录下。示例预期存在 `retriever_multihop/multihop_e5_flat.index`、`retriever_multihop/multihop_corpus.jsonl` 和 `retriever_multihop/e5-base-v2`。准备脚本 `scripts/prepare_multi_hop_reasoning_data.py` 也支持紧凑、带索引的数据集文件。对各脚本运行 `--help` 查看其他存储位置选项。

若使用专属检索GPU，通过 `MULTI_HOP_REASONING_FAISS_BACKEND=gpu` 安装，然后在 `env.custom_envs` 中设置 `MULTI_HOP_REASONING_RETRIEVER_DEVICE` 和 `MULTI_HOP_REASONING_RETRIEVER_FAISS_GPU`。安装脚本固定Python 3.11、NumPy 1.26.4和PyTorch 2.5.1，GPU FAISS版本面向CUDA 12.1。运行前在实际主机验证。

## 运行

```bash
python launch.py --config config/multi_hop_reasoning/evaluation.yaml --check-config
python launch.py --config config/multi_hop_reasoning/evaluation.yaml
```

启动器启动环境及其托管检索器。`env.params` 携带数据集及检索请求设置，`env.custom_envs` 配置服务进程。保持两者的检索器端口一致。示例配置评估16个开发任务，用作环境快速入门。

## 分别验证

基于测试夹具的冒烟测试采用合成检索，E5/FAISS检索链路需通过真实服务单独验证：

```bash
conda run -n multi_hop_reasoning python scripts/smoke_multi_hop_reasoning_env.py --count 4
```

测试真实服务时，先按与YAML一致的 `MULTI_HOP_REASONING_RETRIEVER_*` 环境变量启动 `env_service/launch_script/multi_hop_reasoning.sh`，再通过 `env_service/environments/multi_hop_reasoning/smoke_test.py --help` 传入对应端口与数据集路径进行验证。确认完整模型与环境流水线跑通时，需结合HTTP健康检查核验端到端回答结果。

## 开发者接口

MultiHopReasoningEnv组合dataset_loader、protocol、RetrievalClient和答案评分。service_launcher管理检索进程。任务ID标识数据集和划分，请求继承env.params。

## 扩展此环境

使用稳定ID及明确的答案/公开信息添加数据集。新动作语法需要同步改变协议解析和Agent传输。新检索器必须保留请求/响应契约，或同时替换客户端和服务器。测试格式错误的动作、最终答案、搜索失败、历史恢复及分数。仅提供EnvProfile不会在此启用MUSE监督生成。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 搜索增强的多跳问答环境。 |
| [dataset_loader.py](dataset_loader.py) | `QaRecord`, `MultiHopReasoningDataset`, `dataset_and_split_from_task_id`, `get_multi_hop_reasoning_task_ids`。具有明确公开/私有标签边界的本地数据集加载器。 |
| [evaluator.py](evaluator.py) | `normalize_search_r1_answer`, `normalize_siop_answer`, `AnswerScore`, `evaluate_answer`。SIOP验证评分，支持可选Search-R1兼容配置。 |
| [protocol.py](protocol.py) | `ProtocolError`, `ActionKind`, `ParsedAction`, `parse_action`。Multi-Hop Reasoning rollout的动作协议。 |
| [retrieval_client.py](retrieval_client.py) | `RetrievalError`, `Passage`, `RetrievalClient`。兼容Search-R1/SIOP的本地检索客户端。 |
| [retriever_server.py](retriever_server.py) | `RetrieverBackend`, `AsyncBatchingRetriever`, `LocalE5FaissRetriever`, `create_app`, `main`。遵循Search-R1/SIOP HTTP契约的本地E5 + FAISS检索器。 |
| [multi_hop_reasoning_env.py](multi_hop_reasoning_env.py) | `MultiHopReasoningEnv`。多轮搜索增强问答的环境实现。 |
| [service_launcher.py](service_launcher.py) | `RetrieverSettings`, `run`, `main`。监控Multi-Hop Reasoning EnvService及其可选本地检索器。 |
| [smoke_test.py](smoke_test.py) | `run_smoke`, `main`。端到端测试运行中的Multi-Hop Reasoning EnvService及其真实检索器。 |
