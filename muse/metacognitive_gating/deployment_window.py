"""Outcome-blind rotation over observations of the currently deployed state."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import json

from muse.metacognitive_gating.diagnosis_evidence import failed_before_interaction, family_id


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


class DeploymentWindowSelector:
    """Spread each window across families and rotate their least-recent tasks.

    Only task/family identities determine priority. Rollout IDs (or a content
    digest when absent) identify a deployment observation, never its quality.
    Retained history contains identities and selection ages, not old evidence.
    """

    def __init__(self):
        self._task_last_seen = {}
        self._family_last_seen = {}
        self._selection_count = 0
        self._last_version = None
        self._last_task_ids = []

    def select(
        self,
        results: Sequence[Mapping[str, object]],
        window_size: int,
        *,
        version: object = None,
    ) -> list[dict]:
        """Return unique current tasks; repeated observation versions are stable.

        Callers without rollout IDs may provide an explicit round/version when
        a new evaluation happens to have byte-identical evidence.
        """
        valid = [dict(row) for row in results
                 if not row.get("pseudo", False) and not failed_before_interaction(row)]
        # Stable representative per task even if repeated rollout records arrive
        # out of order. This does not sort on scores or outcome strata.
        by_task = {}
        identities = []
        for row in valid:
            task = str(row.get("task_id", "Unknown"))
            identity = str(row.get("rollout_uid") or _digest(row))
            identities.append((task, identity))
            if task not in by_task or identity < by_task[task][0]:
                by_task[task] = (identity, row)
        limit = max(1, int(window_size))
        observation = (_digest(version) if version is not None else _digest(sorted(identities)), limit)
        if observation == self._last_version:
            return [dict(by_task[task][1]) for task in self._last_task_ids]

        groups = defaultdict(list)
        for task, (_, row) in by_task.items():
            groups[family_id(row)].append(task)
        for tasks in groups.values():
            tasks.sort(key=lambda task: (self._task_last_seen.get(task, -1), _digest(task)))
        counts = Counter()
        selected = []
        while groups and len(selected) < limit:
            family = min(groups, key=lambda name: (
                counts[name], self._family_last_seen.get(name, -1), _digest(name)))
            task = groups[family].pop(0)
            if not groups[family]:
                del groups[family]
            selected.append(task)
            counts[family] += 1
            self._selection_count += 1
            self._family_last_seen[family] = self._selection_count
            self._task_last_seen[task] = self._selection_count
        self._last_version = observation
        self._last_task_ids = selected
        return [dict(by_task[task][1]) for task in selected]
