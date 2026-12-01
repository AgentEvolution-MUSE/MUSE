"""Lazy public exports for symbolic integration."""

from __future__ import annotations

from typing import Any

from muse.type_contracts import SymbolicIntegrationManagerRef, TokenizerRef

__all__ = [
    "SymbolicIntegrationManager",
    "DynamicPromptResult",
    "RagCandidate",
    "RagDrop",
    "RagTrace",
    "load_symbolic_integration_manager",
]


def load_symbolic_integration_manager(
    config: dict[str, Any],
    *,
    tokenizer: TokenizerRef,
    type: str = "base",
) -> SymbolicIntegrationManagerRef:
    if type != "base":
        raise ValueError(f"unknown symbolic integration manager type: {type}")
    from muse.symbolic_integration.symbolic_integration_manager import (
        SymbolicIntegrationManager,
    )

    return SymbolicIntegrationManager(config, tokenizer=tokenizer)


def __getattr__(name: str):
    if name == "SymbolicIntegrationManager":
        from muse.symbolic_integration.symbolic_integration_manager import (
            SymbolicIntegrationManager,
        )

        return SymbolicIntegrationManager
    if name in {"DynamicPromptResult", "RagCandidate", "RagDrop", "RagTrace"}:
        from muse.symbolic_integration import models

        return getattr(models, name)
    if name == "load_symbolic_integration_manager":
        return load_symbolic_integration_manager
    raise AttributeError(name)
