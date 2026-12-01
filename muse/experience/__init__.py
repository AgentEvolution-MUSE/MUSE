"""Lazy public exports for optional symbolic implementations."""
from importlib import import_module

_EXPORTS = {'ExperienceManager': 'experience_manager', 'ExperienceGenerator': 'experience_generator'}
__all__ = list(_EXPORTS)

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
