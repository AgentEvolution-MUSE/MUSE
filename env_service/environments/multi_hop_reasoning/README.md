[English](README.md) | [简体中文](README.zh-CN.md)

# Multi-Hop Reasoning environment

Multi-Hop Reasoning runs EnvService and an E5/FAISS retriever in a separate Conda environment, while the model runs in the main MUSE environment. The example preset defaults to CPU retrieval to keep model inference memory isolated.

## Install and prepare assets

Run from the repository root on Linux:

```bash
MULTI_HOP_REASONING_FAISS_BACKEND=cpu bash env_service/environments/multi_hop_reasoning/install.sh
conda run -n multi_hop_reasoning python scripts/download_multi_hop_reasoning_data.py
conda run -n multi_hop_reasoning python scripts/download_multi_hop_reasoning_retriever.py
conda run -n multi_hop_reasoning python scripts/build_multi_hop_reasoning_retriever.py --index-type flat --device cpu --batch-size 32
conda run -n multi_hop_reasoning python scripts/verify_multi_hop_reasoning_environment.py --faiss-backend cpu
```

The downloads and index may be large. Assets live under the ignored `data/multi_hop_reasoning` directory. The example expects `retriever_multihop/multihop_e5_flat.index`, `retriever_multihop/multihop_corpus.jsonl` and `retriever_multihop/e5-base-v2`. The preparation script `scripts/prepare_multi_hop_reasoning_data.py` also supports compact, indexed dataset files. Run each script with `--help` for alternate locations.

For a dedicated retrieval GPU, install with `MULTI_HOP_REASONING_FAISS_BACKEND=gpu`, then set `MULTI_HOP_REASONING_RETRIEVER_DEVICE` and `MULTI_HOP_REASONING_RETRIEVER_FAISS_GPU` in `env.custom_envs`. The installer pins Python 3.11, NumPy 1.26.4 and PyTorch 2.5.1, while the GPU FAISS variant targets CUDA 12.1. Verify it on the actual host before running.

## Run

```bash
python launch.py --config config/multi_hop_reasoning/evaluation.yaml --check-config
python launch.py --config config/multi_hop_reasoning/evaluation.yaml
```

The launcher starts the environment and its managed retriever. `env.params` carries dataset and retrieval request settings, and `env.custom_envs` configures the service process. Keep the retriever port consistent between them. The example preset evaluates 16 development tasks as an environment quick start.

## Verify separately

A fixture smoke run exercises synthetic retrieval only and requires a separate E5/FAISS check:

```bash
conda run -n multi_hop_reasoning python scripts/smoke_multi_hop_reasoning_env.py --count 4
```

For a real service test, start `env_service/launch_script/multi_hop_reasoning.sh` with the same `MULTI_HOP_REASONING_RETRIEVER_*` variables as the YAML, then run `env_service/environments/multi_hop_reasoning/smoke_test.py --help` to select matching ports and dataset paths. Full verification of the model and environment pipeline requires confirming end-to-end answers in addition to HTTP health checks.

## Developer interfaces

MultiHopReasoningEnv composes dataset_loader, protocol, RetrievalClient and answer scoring. service_launcher owns retrieval processes. Task IDs identify dataset and split, and env.params are inherited by requests.

## Extending this environment

Add datasets with stable IDs and explicit answers/public information. Change protocol parsing and Agent transport together for new action syntax. A new retriever must preserve the request/response contract or replace both client and server. Test malformed actions, final answers, search failures, history restoration and scores. An EnvProfile alone does not enable MUSE supervision generation here.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Search-augmented multi-hop QA environment. |
| [dataset_loader.py](dataset_loader.py) | `QaRecord`, `MultiHopReasoningDataset`, `dataset_and_split_from_task_id`, `get_multi_hop_reasoning_task_ids`. Local dataset loader with an explicit public/private label boundary. |
| [evaluator.py](evaluator.py) | `normalize_search_r1_answer`, `normalize_siop_answer`, `AnswerScore`, `evaluate_answer`. SIOP validation scoring with an optional Search-R1 compatibility profile. |
| [protocol.py](protocol.py) | `ProtocolError`, `ActionKind`, `ParsedAction`, `parse_action`. Action protocol for Multi-Hop Reasoning rollouts. |
| [retrieval_client.py](retrieval_client.py) | `RetrievalError`, `Passage`, `RetrievalClient`. Search-R1/SIOP-compatible local retrieval client. |
| [retriever_server.py](retriever_server.py) | `RetrieverBackend`, `AsyncBatchingRetriever`, `LocalE5FaissRetriever`, `create_app`, `main`. Local E5 + FAISS retriever with the Search-R1/SIOP HTTP contract. |
| [multi_hop_reasoning_env.py](multi_hop_reasoning_env.py) | `MultiHopReasoningEnv`. Environment implementation for multi-turn search-augmented QA. |
| [service_launcher.py](service_launcher.py) | `RetrieverSettings`, `run`, `main`. Supervise the Multi-Hop Reasoning EnvService and its optional local retriever. |
| [smoke_test.py](smoke_test.py) | `run_smoke`, `main`. Exercise a running Multi-Hop Reasoning EnvService and its real retriever end to end. |
