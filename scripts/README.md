[English](README.md) | [简体中文](README.zh-CN.md)

# Multi-Hop Reasoning asset preparation tools

Download datasets/model assets, prepare compact records, build search indices and verify environment installation.

## Interfaces and ownership

Run `--help` on each script for CLI options. download_multi_hop_reasoning_data and download_multi_hop_reasoning_retriever fetch assets. prepare_multi_hop_reasoning_data builds indexed records, and build_multi_hop_reasoning_retriever builds FAISS indices. verify_multi_hop_reasoning_environment checks dependencies, and smoke_multi_hop_reasoning_env runs fixture retrieval.

## Configuration

Default assets live under data/multi_hop_reasoning. Keep index type, encoder and output paths consistent with env.params and MULTI_HOP_REASONING_RETRIEVER_* service settings.

## How to extend

For a new dataset, convert records into the supported question/answer schema with stable namespaced IDs. For a new retriever, update protocol, backend and preparation assets together. Keep download, preprocessing and serving separate.

See the [extension guide](../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Run downloads and index building as standalone asset-preparation jobs, verifying counts, dimensions, corpus/index alignment, and model versions. Run a real retriever check to validate E5 and FAISS alongside local fixture smoke tests.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [build_multi_hop_reasoning_retriever.py](build_multi_hop_reasoning_retriever.py) | `iter_passages`, `build_corpus`, `resolve_device`, `encode_batches`, `create_index`, `build_index`. Build an E5 FlatIP or compact SQ8 index for the multi-hop QA corpora. |
| [download_multi_hop_reasoning_data.py](download_multi_hop_reasoning_data.py) | `download`, `safe_extract`, `main`. Download and prepare the minimal Multi-Hop Reasoning dataset bundle. |
| [download_multi_hop_reasoning_retriever.py](download_multi_hop_reasoning_retriever.py) | `download`, `main`. Download E5 assets for the lightweight or full Wiki-18 retriever profile. |
| [prepare_multi_hop_reasoning_data.py](prepare_multi_hop_reasoning_data.py) | `iter_json_array`, `iter_rows`, `extract_answers`, `prepare`, `main`. Build compact random-access Multi-Hop Reasoning files from downloaded datasets. |
| [smoke_multi_hop_reasoning_env.py](smoke_multi_hop_reasoning_env.py) | `FixtureRetriever`, `main`. Run a local Multi-Hop Reasoning lifecycle smoke test without a retriever service. |
| [verify_multi_hop_reasoning_environment.py](verify_multi_hop_reasoning_environment.py) | `validate_environment`, `validate_faiss_module`, `run_faiss_gpu_smoke`, `validate_assets`, `main`. Verify the standalone Multi-Hop Reasoning runtime, FAISS backend, and retriever assets. |
