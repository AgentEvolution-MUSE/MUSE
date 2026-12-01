"""Remove unreferenced per-round archives after deployment arbitration."""

import os
from pathlib import Path
import re
import shutil


def prune_evolution_checkpoints(run_dir, *, keep_every_evolution, protected_paths, logger):
    """Keep live recovery dependencies; only explicit False enables deletion.

    Unique candidate paths and rolling saves still exist during an evolution.
    This helper is called only after evaluation/restoration, never during save.
    """
    if keep_every_evolution is not False:
        return []
    root = Path(run_dir)
    if root.is_symlink() or not root.is_dir():
        return []
    try:
        root = root.resolve()
        candidates = sorted(p for p in root.iterdir()
                            if re.fullmatch(r'checkpoint_iter_\d+_final', p.name)
                            and p.is_dir())
        pending = [Path(p) for p in protected_paths if p]
        if not pending:
            logger.warning('[CheckpointRetention] No protected model paths; skipping cleanup.')
            return []
        # A symlink archive is never deleted; keep its dependencies intact too.
        pending.extend(p for p in candidates if p.is_symlink())
        protected, scanned, visited = set(), set(), set()

        def scan_error(error):
            raise error

        while pending:
            path = pending.pop().absolute()
            if path in visited:
                continue
            visited.add(path)
            resolved = path.resolve()
            # Resolve parents separately: a relative link with '..' may pass
            # through an archive that the final file's resolve() skips over.
            ancestors = {parent.resolve() for parent in path.parents}
            protected.update((path, resolved, *ancestors))
            # Keep each hop, not just resolve()'s final target. An intermediate
            # link can live inside a different archive, including a parent dir.
            for component in (*path.parents, path):
                if component.is_symlink():
                    pending.append(component.parent / component.readlink())
            # A tokenizer/file reference retains its entire archive. Scan that
            # archive too, since its weights can depend on another checkpoint.
            for candidate in candidates:
                if candidate in path.parents or candidate in resolved.parents or candidate in ancestors:
                    pending.append(candidate)
            if resolved in scanned:
                continue
            scanned.add(resolved)
            if resolved.is_dir():
                # os.walk does not follow directory links. Queue link targets
                # separately so shared weight shards and nested links survive.
                for directory, dirs, files in os.walk(resolved, followlinks=False, onerror=scan_error):
                    for name in dirs + files:
                        child = Path(directory) / name
                        if child.is_symlink():
                            pending.append(child)
    except (OSError, RuntimeError, ValueError) as error:
        logger.warning(f'[CheckpointRetention] Cannot verify model dependencies; skipping cleanup: {error}')
        return []

    removed = []
    for path in candidates:
        if path.is_symlink() or any(path == ref or path in ref.parents for ref in protected):
            continue
        try:
            shutil.rmtree(path)
            removed.append(path.name)
            logger.info(f'[CheckpointRetention] Removed unreferenced checkpoint: {path}')
        except OSError as error:
            logger.warning(f'[CheckpointRetention] Could not remove {path}; continuing: {error}')
    logger.info(f'[CheckpointRetention] checkpoint_every_evolution=false removed={removed} '
                f'protected_archives={[p.name for p in candidates if p.name not in removed]}')
    return removed
