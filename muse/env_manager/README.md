[English](README.md) | [简体中文](README.zh-CN.md)

# Environment process management

Start and monitor the selected service, own the client/thread pool, coordinate restart and release experiment-owned resources.

## Interfaces and ownership

MUSEEnvironmentManager(config) starts the service. get_env_profile(split) obtains task IDs, and env_client is consumed by rollout managers. The built-in engine constructs this manager directly.

## Configuration

env.type, port, server_ip, launch_script, conda_env_name, startup_timeout and worker/retry limits control startup. env.params supplies request defaults, and env.custom_envs is forwarded to the subprocess, including ENV_SERVICE_PLUGINS.

## How to extend

Implement the EnvService contract and a dedicated launcher when adding a new benchmark. A different server ownership or transport model requires direct engine integration.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

The lifecycle assumes local Linux Bash/Conda service management. Changing server_ip alone does not create a remote-only mode. Keep cleanup scoped to experiment ownership. Test startup failure, parameter propagation, release and coordinated restart.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package exports and compatibility imports. |
| [env_manager.py](env_manager.py) | `MUSEEnvironmentManager` |
