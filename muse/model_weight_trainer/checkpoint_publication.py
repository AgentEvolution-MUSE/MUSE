"""Publish completed checkpoint directories with move semantics."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import shutil

from muse.model_weight_trainer.checkpoint_storage import (
    checkpoint_size, require_checkpoint_space, staged_checkpoint,
)


def publish_checkpoint_directory(source: Path, target: Path) -> None:
    """Move ``source`` to ``target``, copying only across filesystems."""
    source = Path(source)
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(str(target))
    try:
        os.replace(source, target)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        require_checkpoint_space(target.parent, checkpoint_size(source))
        with staged_checkpoint(target) as staging:
            shutil.copytree(source, staging, dirs_exist_ok=True)
        shutil.rmtree(source)
