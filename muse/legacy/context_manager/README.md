[English](README.md) | [简体中文](README.zh-CN.md)

# Conversation context management

Maintain task conversation state, construct model-visible context and extract world-interaction content.

## Interfaces and ownership

cmt_base and cmt_linear define the context implementations consumed by MUSEAgent. Their operations save LLM output, update observations and prepare model/environment interactions. Each rollout UID owns its context.

## Configuration

context_manager supplies token budgets and context policy. The text-action Agent branch bypasses Python extraction for BFCL/Multi-Hop Reasoning.

## How to extend

Implement a new context strategy through a custom Agent while preserving training-record and task-isolation contracts. For summarization, specify which original messages remain available to training/scoring.

See the [extension guide](../../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Test truncation, empty responses, thinking/tool tags and cleanup. Do not silently rewrite executed actions. A context policy change can affect paper results even with identical configuration.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |
| [cmt_base.py](cmt_base.py) | `ContextManagerBase`, `ExtendedMessage`, `find_sublist_indices`, `replace_token_ids` |
| [cmt_linear.py](cmt_linear.py) | `prune_system_prompt`, `Linear_CMT` |
