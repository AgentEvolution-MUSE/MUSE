"""Capacity checks and transactional replacement of checkpoint directories."""

from contextlib import contextmanager
import ctypes
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile


def checkpoint_size(path):
    if path is None:
        return 0
    root = Path(path)
    if not root.exists():
        return 0
    return sum(child.stat().st_size for child in root.rglob('*') if child.is_file())


def require_checkpoint_space(target, required_bytes, *, safety_bytes=1024 ** 3):
    directory = Path(target)
    while not directory.exists():
        directory = directory.parent
    required = int(required_bytes) + max(int(safety_bytes), int(required_bytes) // 10)
    available = shutil.disk_usage(directory).free
    if available < required:
        raise OSError(
            errno.ENOSPC,
            f'Insufficient checkpoint space at {target}: required={required} bytes '
            f'available={available} bytes (includes staging and safety margin)',
        )


def validate_checkpoint_weights(path):
    root = Path(path)
    indices = list(root.glob('*.index.json'))
    weight_files = {root / name for name in ('model.safetensors', 'pytorch_model.bin')}
    for index in indices:
        metadata = json.loads(index.read_text())
        weight_map = metadata.get('weight_map')
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f'Checkpoint has an invalid weight index: {index}')
        for filename in set(weight_map.values()):
            shard = root / filename
            if shard.parent != root or not shard.is_file() or shard.stat().st_size == 0:
                raise RuntimeError(f'Checkpoint is missing a complete weight shard: {shard}')
            weight_files.add(shard)
    if not any(weight.is_file() and weight.stat().st_size > 0 for weight in weight_files):
        raise RuntimeError(f'Checkpoint contains no complete model weights: {root}')


_EXCHANGE_FALLBACK_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, 'ENOSYS', None),
        getattr(errno, 'EINVAL', None),
        getattr(errno, 'ENOTEMPTY', None),
        getattr(errno, 'EEXIST', None),
        getattr(errno, 'EOPNOTSUPP', None),
        getattr(errno, 'ENOTSUP', None),
        getattr(errno, 'EPERM', None),
    )
    if code is not None
)


def exchange_directories(source, target):
    """Atomically exchange existing directories without a missing-target window."""
    if os.name != 'posix':
        raise OSError(errno.ENOSYS, 'Atomic checkpoint replacement requires renameat2')
    library = ctypes.CDLL(None, use_errno=True)
    rename = getattr(library, 'renameat2', None)
    if rename is None:
        raise OSError(errno.ENOSYS, 'Atomic checkpoint replacement requires renameat2')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 2) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


def _replace_directory_with_backup(source, target):
    """Replace an existing directory on filesystems without renameat2 RENAME_EXCHANGE."""
    source = Path(source)
    target = Path(target)
    backup = Path(tempfile.mkdtemp(prefix=f'.{target.name}.backup-', dir=target.parent))
    backup.rmdir()
    replaced = False
    try:
        os.rename(target, backup)
        try:
            os.rename(source, target)
            replaced = True
        except Exception:
            if not target.exists() and backup.exists():
                os.rename(backup, target)
            raise
    finally:
        if replaced and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)


@contextmanager
def staged_checkpoint(target, *, replace_existing=False):
    target = Path(target)
    if target.is_symlink():
        raise ValueError(f'Checkpoint destination cannot be a symlink: {target}')
    if target.exists() and not replace_existing:
        raise FileExistsError(str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{target.name}.staging-', dir=target.parent))
    try:
        yield staging
        if target.exists():
            if not replace_existing:
                raise FileExistsError(str(target))
            try:
                exchange_directories(staging, target)
            except OSError as error:
                if error.errno not in _EXCHANGE_FALLBACK_ERRNOS:
                    raise
                _replace_directory_with_backup(staging, target)
        else:
            os.rename(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
