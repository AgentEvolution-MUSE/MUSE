[English](README.md) | [简体中文](README.zh-CN.md)

# Environment service and transport

Expose registered interactive environments through an HTTP service and isolate task instances behind a uniform lifecycle.

## Table of Contents

- [Interfaces and ownership](#interfaces-and-ownership)
- [Configuration](#configuration)
- [How to extend](#how-to-extend)
- [Invariants and validation](#invariants-and-validation)
- [Source map](#source-map)
- [Submodules](#submodules)
- [Minimal external environment](#minimal-external-environment)

## Interfaces and ownership

Concrete BaseEnv subclasses implement constructor(task_id, instance_id, params), get_init_state, step, evaluate, get_info, close and static get_query_list. Registry supports indirect inheritance, rejects conflicting names and permits repeated registration of the same class.

## Configuration

env.params supplies request defaults with per-request overrides. env.custom_envs.ENV_SERVICE_PLUGINS is a comma-separated list of external modules imported in the service and each Ray worker. Modules must be importable in the environment installation.

## How to extend

Register `@Registry.register("my_env")` in your package, implement the lifecycle and provide a launch script invoking `python -m env_service.env_service --env my_env`. An already registered class resolves directly without requiring a matching local directory. Install the package in the environment Conda environment and make it available to workers.

See the [extension guide](../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Initialization returns state and info. Step returns state, reward, is_terminated and info. Evaluate returns a numeric score. Release must handle partial initialization. Test task splits, request defaults, state transitions, cleanup and real process startup separately. Do not duplicate retries for state-changing requests.

Failed or cancelled initialization releases the registered actor. Release claims actor ownership before awaiting cleanup and attempts termination even if environment closure fails. Cleanup continues after an individual failure. BFCL evaluation follows the numeric-score contract, and AppWorld transition errors become observations that preserve the original error.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [base.py](base.py) | `BaseEnv`. Module for the BaseEnv class. |
| [env_client.py](env_client.py) | `safe_log`, `retry_call`, `EnvClient`, `LeakagePreventedEnvClient`, `main` |
| [env_service.py](env_service.py) | `ensure_env`, `import_and_register_env`, `ServiceRequest`, `EnvService`, `lifespan`, `cleanup_loop`. Module for the EnvService class and related functionality. |
| [loading.py](loading.py) | `load_environment_class`. Load environment packages by registered name, including snake_case. |
| [registry.py](registry.py) | `Registry`. This module contains the registry for training boxes. |
| [trajectory.py](trajectory.py) | `Reward`, `Role`, `ToolCall`, `Message`, `ActionMessage`, `StateMessage` |

## Submodules

- [environments](environments/README.md)
- [launch_script](launch_script/README.md)
- [test_script](test_script/README.md)

## Minimal external environment

Save this as `my_env_plugin.py` in an importable package available to the environment service and workers:

```python
from env_service.base import BaseEnv
from env_service.registry import Registry

@Registry.register("demo")
class DemoEnv(BaseEnv):
    def __init__(self, task_id=None, instance_id=None, params=None):
        self.task_id = task_id
        self.instance_id = instance_id
        self.done = False

    def get_init_state(self, params=None):
        return {"state": [{"role": "user", "content": "Reply done."}], "info": {}}

    def step(self, action, params=None):
        self.done = action.get("content", "").strip() == "done"
        return {"state": [{"role": "user", "content": "Accepted" if self.done else "Try again"}], "reward": float(self.done), "is_terminated": self.done, "info": {}}

    def evaluate(self, messages=None, params=None):
        return float(self.done)

    def get_info(self, messages=None, params=None):
        return {"task_id": self.task_id, "instance_id": self.instance_id}

    def close(self):
        return True

    @staticmethod
    def get_query_list(split="train", params=None):
        return [f"{split}_demo"]
```

The service entry point is `ENV_SERVICE_PLUGINS=my_env_plugin python -m env_service.env_service --env demo --portal 127.0.0.1 --port 8136`. A MUSE configuration should select `env.type: demo`, a launcher for this command, and `agent.action_format: text`, enabling evolution components once their environment adapters are implemented. This minimal example illustrates the transport contract.
