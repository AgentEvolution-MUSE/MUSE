"""Rollout manager registry with lazy imports.

Importing the registry must not initialize CUDA or require vLLM.  Concrete
manager modules are loaded only when selected.
"""

from __future__ import annotations

from typing import Any

from muse.type_contracts import (
    EnvironmentManagerRef,
    MUSEAgentRef,
    RolloutManagerRef,
)


from collections.abc import Mapping
from muse.plugins import registry


class _LazyManagerRegistry(Mapping):
    """Read-only compatibility view over the public component registry."""
    def __iter__(self):
        return iter(registry.names("rollout_manager"))

    def __len__(self):
        return len(registry.names("rollout_manager"))

    def __contains__(self, key):
        return key in registry.names("rollout_manager")

    def __getitem__(self, key):
        if key not in self:
            raise KeyError(key)
        return registry.resolve("rollout_manager", key)


mapping = _LazyManagerRegistry()


def load_rollout_manager(
    config: dict,
    agent: MUSEAgentRef,
    env_manager: EnvironmentManagerRef,
    supervision_generation_manager: Any = None,
    type: str = "sync",
    run_dir: str | None = None,
    **kwargs: Any,
) -> RolloutManagerRef:
    from muse.plugins import load_plugins, registry
    load_plugins(config)
    manager_type = registry.resolve("rollout_manager", type)
    return manager_type(
        config=config,
        agent=agent,
        env_manager=env_manager,
        supervision_generation_manager=supervision_generation_manager,
        run_dir=run_dir,
        **kwargs,
    )


def __getattr__(name: str) -> Any:
    aliases = {
        "AsyncRolloutManager": "async",
        "SyncRolloutManager": "sync",
    }
    if name in aliases:
        return mapping[aliases[name]]
    raise AttributeError(name)


__all__ = [
    "AsyncRolloutManager",
    "SyncRolloutManager",
    "load_rollout_manager",
    "mapping",
]
