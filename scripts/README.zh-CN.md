[English](README.md) | [简体中文](README.zh-CN.md)

# Multi-Hop Reasoning资产准备工具

下载数据集/模型资产，准备紧凑记录，构建搜索索引并验证环境安装。

## 接口与职责

对各脚本运行 `--help` 查看参数。download_multi_hop_reasoning_data和download_multi_hop_reasoning_retriever获取资产，prepare_multi_hop_reasoning_data构建带索引记录，build_multi_hop_reasoning_retriever构建FAISS索引，verify_multi_hop_reasoning_environment检查依赖，smoke_multi_hop_reasoning_env运行夹具检索。

## 配置

默认资产位于data/multi_hop_reasoning下。保持索引类型、编码器和输出路径与env.params及MULTI_HOP_REASONING_RETRIEVER_* 服务设置一致。

## 扩展方式

对于新数据集，将记录转换为支持的问答模式，并使用带命名空间的稳定ID。对于新检索器，同步更新协议、后端和准备资产。保持下载、预处理和服务相互分离。

注册与YAML示例见[扩展指南](../docs/extending.zh-CN.md)。

## 不变条件与验证

下载与索引构建应作为独立的资产准备流程执行，并核验数量、维度、语料与索引对齐及模型版本。除本地夹具冒烟测试外，需通过真实检索服务验证E5与FAISS。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [build_multi_hop_reasoning_retriever.py](build_multi_hop_reasoning_retriever.py) | `iter_passages`, `build_corpus`, `resolve_device`, `encode_batches`, `create_index`, `build_index`. 为多跳问答语料构建E5 FlatIP或紧凑SQ8索引。 |
| [download_multi_hop_reasoning_data.py](download_multi_hop_reasoning_data.py) | `download`, `safe_extract`, `main`. 下载并准备最小Multi-Hop Reasoning数据集包。 |
| [download_multi_hop_reasoning_retriever.py](download_multi_hop_reasoning_retriever.py) | `download`, `main`. 为轻量或完整Wiki-18检索器配置下载E5资产。 |
| [prepare_multi_hop_reasoning_data.py](prepare_multi_hop_reasoning_data.py) | `iter_json_array`, `iter_rows`, `extract_answers`, `prepare`, `main`. 根据已下载数据集构建紧凑、可随机访问的Multi-Hop Reasoning文件。 |
| [smoke_multi_hop_reasoning_env.py](smoke_multi_hop_reasoning_env.py) | `FixtureRetriever`, `main`. 无需检索服务即可运行本地Multi-Hop Reasoning生命周期冒烟测试。 |
| [verify_multi_hop_reasoning_environment.py](verify_multi_hop_reasoning_environment.py) | `validate_environment`, `validate_faiss_module`, `run_faiss_gpu_smoke`, `validate_assets`, `main`. 验证独立Multi-Hop Reasoning运行时、FAISS后端及检索器资产。 |
