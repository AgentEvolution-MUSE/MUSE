[English](README.md) | [简体中文](README.zh-CN.md)

# Environment launch scripts

These Bash entry points start AppWorld, BFCL or Multi-Hop Reasoning from the repository root. The first argument is the service port. Preserve caller-supplied asset paths and environment variables.

## Add a launcher

Resolve the script directory, change to the repository root, export the required PYTHONPATH and invoke `exec` to launch the service. Select the script through env.launch_script and env.conda_env_name. External implementations can be imported via ENV_SERVICE_PLUGINS in both service and worker processes.

## Existing scripts

- [appworld.sh](appworld.sh): AppWorld and APPWORLD_ROOT.
- [bfcl.sh](bfcl.sh): BFCL processed tasks, split IDs and evaluator assets.
- [multi_hop_reasoning.sh](multi_hop_reasoning.sh): Multi-Hop Reasoning supervisor and managed retrieval.

## Validation

Run bash -n on each file for syntax checks, then verify dependencies, data, and ports by starting the Linux service in its Conda environment. Keep process cleanup scoped to the launched service and preserve existing credentials.
