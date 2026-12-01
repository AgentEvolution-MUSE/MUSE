"""Load environment packages using their registered names, including snake_case."""
import os
from importlib import import_module
from env_service.registry import Registry


def load_environment_class(name, module_name=None):
    # Import in both the service and each Ray worker process.
    for plugin in os.environ.get("ENV_SERVICE_PLUGINS", "").split(","):
        if plugin.strip():
            import_module(plugin.strip())
    if name in Registry.list() and module_name is None:
        return Registry.get(name)
    module = import_module(f"env_service.environments.{name}.{module_name or name + '_env'}")
    if name in Registry.list():
        return Registry.get(name)
    # Preserve class-name compatibility for older, undecorated environments.
    cls = getattr(module, f"{name.capitalize()}Env")
    Registry.register(name)(cls)
    return cls
