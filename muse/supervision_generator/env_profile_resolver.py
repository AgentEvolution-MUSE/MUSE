"""Resolve the EnvProfile used by Supervision Generation."""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

from muse.supervision_generator.env_profile import (
    EnvProfile,
    apply_task_preference_config,
)
from muse.supervision_generator.prelude_profiles import get_prelude_profile


def _configured_profile_path(configured_path) -> Optional[Path]:
    if configured_path is None:
        return None
    if isinstance(configured_path, str):
        path_value = configured_path
        if not path_value.strip():
            return None
    elif isinstance(configured_path, os.PathLike):
        try:
            path_value = os.fspath(configured_path)
        except TypeError as exc:
            raise ValueError(
                "env_profile_path must be a non-empty str or os.PathLike; "
                f"got {configured_path!r}"
            ) from exc
        if isinstance(path_value, bytes):
            path_value = os.fsdecode(path_value)
        if not isinstance(path_value, str) or not path_value.strip():
            raise ValueError(
                "env_profile_path must resolve to a non-empty path; "
                f"got {configured_path!r}"
            )
    else:
        raise ValueError(
            "env_profile_path must be a non-empty str or os.PathLike; "
            f"got {configured_path!r}"
        )
    return Path(path_value).expanduser().resolve()


def resolve_env_profile(
    env_type: str,
    supervision_generator_config: Dict,
    explicit_profile: Optional[EnvProfile] = None,
) -> Tuple[EnvProfile, str]:
    """Resolve and validate a profile using the documented source priority."""
    q_cfg = supervision_generator_config or {}

    if explicit_profile is not None:
        if not isinstance(explicit_profile, EnvProfile):
            raise TypeError(
                "explicit_profile must be an EnvProfile; "
                f"got {type(explicit_profile).__name__}"
            )
        profile = explicit_profile
        source = "explicit"
    else:
        configured_path = q_cfg.get("env_profile_path")
        resolved_path = _configured_profile_path(configured_path)
        if resolved_path is not None:
            if not resolved_path.is_file():
                raise FileNotFoundError(
                    f"Configured EnvProfile file does not exist: {resolved_path}"
                )
            profile = EnvProfile.load(resolved_path)
            source = f"file:{resolved_path}"
        else:
            normalized_env_type = (env_type or "").strip().lower()
            profile = get_prelude_profile(normalized_env_type)
            if profile is not None:
                source = f"prelude:{normalized_env_type}"
            else:
                profile = EnvProfile()
                source = "default"

    apply_task_preference_config(
        profile,
        q_cfg.get("task_preference"),
        source=f"{source}:task_preference",
    )
    profile.validate(source=source)
    return profile, source
