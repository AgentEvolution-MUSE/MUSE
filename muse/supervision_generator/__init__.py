"""Self-supervision_generation package with lazy public imports."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "SupervisionGenerationManager": (
        "muse.supervision_generator.supervision_generation_manager",
        "SupervisionGenerationManager",
    ),
    "EnvProfile": ("muse.supervision_generator.env_profile", "EnvProfile"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    return getattr(import_module(module_name), attribute)


__all__ = list(_EXPORTS)
