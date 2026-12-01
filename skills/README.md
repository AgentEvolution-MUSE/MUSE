[English](README.md) | [简体中文](README.zh-CN.md)

# Repository development skills

The [muse-development skill](muse-development/SKILL.md) guides an AI coding assistant in implementing new evolution strategies through the existing extension points of MUSE. It covers boundary selection, optional components, shared inference, environment limits, local verification and bilingual documentation.

The skill remains self-contained inside this repository. Clients that support automatic discovery can load `skills/` directly, and explicit file instructions work across all clients.

Start with this prompt from the MUSE checkout:

```text
Read skills/muse-development/SKILL.md and follow it for this task.
Read docs/README.md, then inspect the current Git status and relevant code.
Implement the evolution strategy described in my next message.
Preserve the reference paper implementation and validate changes with --check-config and focused local checks.
```

If the client has already registered the skill, it may also be invoked by name as `$muse-development`. The bundle contains `SKILL.md`, UI metadata in `agents/openai.yaml`, and a focused `references/extension-contracts.md`. Its paths are portable, allowing the assistant to locate the actual MUSE checkout directly.

This skill guides the concrete implementation task requested by the developer, while method selection, experiment execution, and Git operations remain under explicit developer control.
