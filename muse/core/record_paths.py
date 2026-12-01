"""Artifact-root helpers shared by Engine launch and lightweight tests."""

from pathlib import Path
from typing import Mapping, Union


ConfigValue = Union[object, None, bool, int, float, str]


def resolve_record_root(
    config: Mapping[str, object],
) -> Path:
    """Resolve the per-run artifact parent without touching runtime services."""
    engine = config.get("engine", {})
    if not isinstance(engine, Mapping):
        engine = {}
    value = engine.get("record_dir", "DebugEvalRecord")
    return Path(str(value or "DebugEvalRecord"))
