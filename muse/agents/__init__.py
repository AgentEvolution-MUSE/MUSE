"""Lazy public Agent exports."""

from __future__ import annotations

from typing import Any

from muse.configuration import normalize_model_runtime_config
from muse.type_contracts import MUSEAgentRef

__all__ = ["MUSEAgent", "MUSEDPAgent", "load_agent"]


def load_agent(config, type: str = "base") -> MUSEAgentRef:
    from muse.plugins import load_plugins, registry
    load_plugins(config)
    agent_cls = registry.resolve("agent", type)
    return agent_cls(normalize_model_runtime_config(config))


def __getattr__(name: str) -> Any:
    if name == "MUSEAgent":
        from muse.agents.base_agent import MUSEAgent

        return MUSEAgent
    if name == "MUSEDPAgent":
        from muse.agents.dp_agent import MUSEDPAgent

        return MUSEDPAgent
    if name == "load_agent":
        return load_agent
    raise AttributeError(name)
