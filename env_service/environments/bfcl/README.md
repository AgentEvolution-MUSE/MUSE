[English](README.md) | [简体中文](README.zh-CN.md)

# BFCL environment

This adapter supports the `multi_turn_base` interaction flow. It consumes Qwen-style `<tool_call>` messages, executes BFCL functions and invokes the upstream evaluator. It does not provide MUSE-specific tool mining or synthetic-task adapters.

From the repository root on the Linux server:

```bash
bash env_service/environments/bfcl/setup.sh
python launch.py --config config/bfcl/evaluation.yaml --check-config
python launch.py --config config/bfcl/evaluation.yaml
```

The setup creates a separate `bfcl` Conda environment and prepares train/val IDs. Set `BFCL_SOURCE_DIR` to an existing Gorilla checkout, and `BFCL_REV` to the target upstream revision for the experiment. Existing checkouts remain at their current revision without automatic pulls. The installed SHA is recorded in `bfcl_data/upstream_revision.txt`, and validation covers the pinned upstream revision.

Override `BFCL_DATA_PATH`, `BFCL_SPLID_ID_PATH` (upstream spelling), and `BFCL_ANSWER_PATH` through shell variables or `env.custom_envs` for existing assets. The launcher respects these overrides, and models remain under `MUSE_MODEL_ROOT`. The example preset evaluates 16 validation tasks by default. Increase `evaluation.max_tasks` for a full run.

An optional container can be built from the repository root:

```bash
docker build -f env_service/environments/bfcl/Dockerfile -t muse-bfcl .
```

For repeatable builds, pass `--build-arg BFCL_REV=<your-tested-commit>`.

## Developer interfaces

BfclEnv consumes Qwen tool_call tags and delegates execution/evaluation to EnvHandler. bfcl_dataprocess prepares multi_turn_base data and train/val IDs, and generic test/dev aliases can resolve to val.

## Extending this environment

A new category requires aligned preprocessing, function schemas, conversation handling and evaluator integration under a separate configuration. Pin a tested upstream Gorilla revision. Do not infer support for all upstream categories. Test malformed calls, multiple tool responses, termination and release before live evaluator runs.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [bfcl_dataprocess.py](bfcl_dataprocess.py) | `bfcl_task_preprocess`. Prepare BFCL task schemas and deterministic train/validation splits. Write processed JSONL and split-ID files. |
| [bfcl_env.py](bfcl_env.py) | `parse_assistant_content_to_tool_calls`, `tools_schema_to_qwen_prompt`, `tool_message_to_qwen_text`, `BfclEnv`. This file is part of https://github.com/ShishirPatil/gorilla |
| [env_handler.py](env_handler.py) | `EnvHandler`, `env_step` |
