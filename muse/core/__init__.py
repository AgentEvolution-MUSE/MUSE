"""Public Engine factory.

The former parallel ``base`` Engine has been retired.  ``base`` remains a
configuration compatibility alias, but both names construct the Evolver-based
engine.
"""

from __future__ import annotations

from typing import Any

from muse.configuration import normalize_model_runtime_config
from muse.type_contracts import EvolutionEngineRef


def load_engine(
    config: dict[str, Any],
    type: str = "evolution",
) -> EvolutionEngineRef:
    from muse.plugins import load_plugins, registry
    load_plugins(config)
    engine_cls = registry.resolve("engine", type)
    return engine_cls(normalize_model_runtime_config(config))


def __getattr__(name: str):
    if name in {"MUSEEngine", "MUSEEvolutionEngine"}:
        from muse.core.evolution_engine import MUSEEvolutionEngine

        return MUSEEvolutionEngine
    raise AttributeError(name)


__all__ = [
    "MUSEEngine",
    "MUSEEvolutionEngine",
    "load_engine"
]
