"""Public MUSE package exports.

Heavy runtime dependencies such as vLLM are imported only when their public
symbols are requested.  This keeps lightweight infrastructure modules usable
for configuration, orchestration, and unit tests without a GPU environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "MUSEAgent",
    "load_agent",
    "MUSEEngine",
    "MUSEEvolutionEngine",
    "load_engine",
]

if TYPE_CHECKING:
    from muse.agents import MUSEAgent, load_agent
    from muse.core import MUSEEngine, MUSEEvolutionEngine, load_engine


def __getattr__(name: str) -> Any:
    if name in {"MUSEAgent", "load_agent"}:
        from muse import agents

        return getattr(agents, name)
    if name in {"MUSEEngine", "MUSEEvolutionEngine", "load_engine"}:
        from muse import core

        return getattr(core, name)
    raise AttributeError(f"module 'muse' has no attribute {name!r}")

