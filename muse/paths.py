"""Resolve installation paths without changing experiment settings."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path, PurePosixPath
import re
import shlex

REPO_ROOT = Path(__file__).resolve().parents[1]
_PATH_FIELDS = {
    ('env', 'launch_script'), ('env', 'appworld_root'), ('env', 'conda_activate_path'),
    ('engine', 'record_dir'), ('engine', 'checkpoint_save_root_dir'), ('engine', 'save_root_dir'),
    ('functional_toolset', 'toolset_dir'),
}
_MODEL_FIELDS = {
    ('model_runtime', 'model_path'), ('agent', 'model_path'),
    ('experience', 'embedding_model'), ('experience', 'rerank_model'),
    ('symbolic_embedding', 'model'), ('functional_toolset', 'embedding_model'),
    ('context_manager', 'rag_injection', 'consistency_nli_model_name'),
}
_VARIABLE = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)')


def resolve_config_paths(config: dict, *, repo_root: Path | None = None) -> dict:
    """Expand variables only in path fields; resolve relative paths at the repo.

    Bare Hugging Face model IDs remain unchanged. Explicit relative local model
    paths should start with ``./`` or use ``${MUSE_MODEL_ROOT}``.
    """
    root = Path(repo_root or REPO_ROOT).resolve()
    variables = dict(os.environ)
    variables['MUSE_REPO_ROOT'] = str(root)
    variables.setdefault('MUSE_MODEL_ROOT', str(root / 'models'))
    variables.setdefault('MUSE_OUTPUT_ROOT', str(root / 'outputs'))
    result = deepcopy(config)
    for field in _PATH_FIELDS | _MODEL_FIELDS:
        parent = result
        for name in field[:-1]:
            parent = parent.get(name, {})
            if not isinstance(parent, dict):
                break
        if not isinstance(parent, dict):
            continue
        value = parent.get(field[-1])
        if not isinstance(value, str) or not value:
            continue
        def expand(match):
            name = match.group(1) or match.group(2)
            if name not in variables:
                raise ValueError(f'Unset environment variable {name} in {".".join(field)}')
            return variables[name]
        expanded = os.path.expanduser(_VARIABLE.sub(expand, value))
        if PurePosixPath(expanded).is_absolute() and not Path(expanded).is_absolute():
            # Keep Linux deployment paths intact while checking configs on Windows.
            parent[field[-1]] = expanded
            continue
        local = field in _PATH_FIELDS or value.startswith(('.', '~', '$')) or Path(expanded).is_absolute()
        if local:
            path = Path(expanded)
            expanded = str(path if path.is_absolute() else root / path)
        parent[field[-1]] = expanded
    return result


def environment_launch_script(config: dict, *, repo_root: Path | None = None) -> str:
    """Return the effective environment script, including the default path."""
    root = Path(repo_root or REPO_ROOT).resolve()
    env = resolve_config_paths(config, repo_root=root).get('env', {})
    return env.get('launch_script') or str(
        root / 'env_service/launch_script' / f"{env.get('type', 'appworld')}.sh")


def environment_launch_command(config: dict, *, repo_root: Path | None = None) -> str:
    """Build a quoted AppWorld command with optional explicit Conda activation."""
    root = Path(repo_root or REPO_ROOT).resolve()
    env = resolve_config_paths(config, repo_root=root).get('env', {})
    env_type = env.get('type', 'appworld')
    script = environment_launch_script(config, repo_root=root)
    command = f'bash {shlex.quote(str(script))} {shlex.quote(str(env.get("port", 8080)))}'
    data_root = env.get('appworld_root')
    if env_type == 'appworld' and data_root:
        command = f'APPWORLD_ROOT={shlex.quote(str(data_root))} ' + command
    name = shlex.quote(str(env.get('conda_env_name', env_type)))
    activate = env.get('conda_activate_path') or os.environ.get('CONDA_ACTIVATE_PATH')
    if activate:
        activate = os.path.expanduser(os.path.expandvars(str(activate)))
        return f'source {shlex.quote(activate)} {name} && {command}'
    conda = shlex.quote(os.environ.get('CONDA_EXE') or 'conda')
    prefix = f'{conda} run --no-capture-output -n {name} '
    if env_type == 'appworld' and data_root:
        return f'APPWORLD_ROOT={shlex.quote(str(data_root))} {prefix}bash {shlex.quote(str(script))} {shlex.quote(str(env.get("port", 8080)))}'
    return prefix + command


def output_path(name: str) -> Path:
    """Return a portable default location under MUSE_OUTPUT_ROOT."""
    config = resolve_config_paths({'engine': {'checkpoint_save_root_dir': '${MUSE_OUTPUT_ROOT}'}})
    return Path(config['engine']['checkpoint_save_root_dir']) / name


def checkpoint_save_root(config: dict) -> Path:
    """Return the configured checkpoint root, supporting legacy engine.save_root_dir."""
    engine = config.get('engine', {}) if isinstance(config, dict) else {}
    root = engine.get('checkpoint_save_root_dir') or engine.get('save_root_dir')
    return Path(root) if root else output_path('checkpoints')
