"""Optional YAML inheritance with explicit replacement and cycle detection."""
from copy import deepcopy
from pathlib import Path
import yaml
from muse.paths import REPO_ROOT, resolve_config_paths


def merge_config(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(config_path):
    path = Path(config_path).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path

    def read(path, stack):
        path = path.resolve()
        if path in stack:
            raise ValueError(f"YAML inheritance cycle: {path}")
        with path.open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        if not isinstance(data, dict):
            raise ValueError(f"Experiment YAML must contain a mapping: {path}")
        parents = data.pop("extends", [])
        if isinstance(parents, str):
            parents = [parents]
        if not isinstance(parents, list) or not all(isinstance(p, str) for p in parents):
            raise ValueError("extends must be a filename or a list of filenames")
        result = {}
        for parent in parents:
            result = merge_config(result, read(path.parent / parent, (*stack, path)))
        return merge_config(result, data)

    return resolve_config_paths(read(path, ()))
