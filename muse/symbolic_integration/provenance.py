"""Trainer-scoped provenance observations for Symbolic context delivery."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping


def _payload_value(payload: Any, name: str, default: Any = None) -> Any:
    if isinstance(payload, Mapping):
        return payload.get(name, default)
    return getattr(payload, name, default)


def _normalized_ids(values: Any) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, (str, int)):
        values = [values]
    result = set()
    for value in values:
        normalized = str(value or "").strip()
        if normalized and normalized != "unknown":
            result.add(normalized)
    return result


@dataclass(frozen=True)
class SymbolicProvenancePolicy:
    """Describe provenance isolation for one ModelWeight Trainer task."""

    active: bool
    task_kind: str
    task_id: str
    source_task_id: str | None
    evolve_iteration: int

    @classmethod
    def for_trainer_task(
        cls,
        task_id: str,
        metadata: Mapping[str, Any] | None,
        evolve_iteration: int,
    ) -> "SymbolicProvenancePolicy":
        normalized_task_id = str(task_id or "").strip()
        source_task_id = str(
            (metadata or {}).get("source_task_id") or ""
        ).strip()
        is_synthetic = bool(
            source_task_id and source_task_id != normalized_task_id
        )
        return cls(
            active=is_synthetic,
            task_kind="synthetic" if is_synthetic else "original",
            task_id=normalized_task_id,
            source_task_id=source_task_id or None,
            evolve_iteration=int(evolve_iteration),
        )

    @property
    def excluded_source_task_ids(self) -> tuple[str, ...]:
        if not self.active:
            return ()
        return tuple(
            sorted(
                _normalized_ids([self.task_id, self.source_task_id])
            )
        )

    def _asset_source_task_ids(self, payload: Any) -> set[str]:
        source_ids = _normalized_ids(_payload_value(payload, "source_task_id"))
        source_ids.update(
            _normalized_ids(_payload_value(payload, "source_task_ids"))
        )
        source_ids.update(
            _normalized_ids(
                _payload_value(payload, "training_support_task_ids")
            )
        )
        return source_ids

    def drop_reason(self, asset_type: str, payload: Any) -> str | None:
        """Keep every asset eligible while validating its provenance shape."""
        self.observation_reasons(asset_type, payload)
        return None

    def observation_reasons(
        self,
        asset_type: str,
        payload: Any,
    ) -> tuple[str, ...]:
        """Describe provenance relationships independently of eligibility."""
        if not self.active:
            return ()
        if asset_type not in {"experience", "principle", "tool"}:
            raise ValueError(f"unsupported symbolic asset type: {asset_type!r}")

        source_task_ids = self._asset_source_task_ids(payload)
        reasons = []
        if asset_type == "experience":
            direct_source_task_ids = _normalized_ids(
                _payload_value(payload, "source_task_id")
            )
            if self.task_id in direct_source_task_ids:
                reasons.append("same_source")
            if (
                self.source_task_id
                and self.source_task_id in direct_source_task_ids
            ):
                reasons.append("same_root")
        else:
            lineage = set(self.excluded_source_task_ids)
            if lineage.intersection(source_task_ids):
                reasons.append("same_source")
            if source_task_ids and source_task_ids.issubset(lineage):
                reasons.append("lineage_only")

        created_iteration = _payload_value(
            payload,
            "created_at_evolve_iteration",
        )
        if created_iteration is None or created_iteration == "":
            return tuple(reasons)
        try:
            if int(created_iteration) == self.evolve_iteration:
                reasons.append("same_round")
        except (TypeError, ValueError):
            pass
        return tuple(reasons)

    def to_trace_metadata(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "decision": "record_only",
            "task_kind": self.task_kind,
            "task_id": self.task_id,
            "source_task_id": self.source_task_id,
            "excluded_source_task_ids": [],
            "experience_excluded_source_task_ids": [],
            "observed_root_source_task_id": self.source_task_id,
            "excluded_evolve_iteration": (
                None
            ),
            "observed_evolve_iteration": self.evolve_iteration,
            "same_round_action": "record_only",
        }

    def cache_fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_trace_metadata(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def provenance_candidate_filter(
    policy: SymbolicProvenancePolicy | None,
    asset_type: str,
    on_drop: Callable[[Any, str], None] | None = None,
):
    """Build a retrieval-manager predicate without coupling managers to policy."""
    if policy is None or not policy.active:
        return None

    def is_eligible(payload: Any) -> bool:
        reason = policy.drop_reason(asset_type, payload)
        if reason is not None and on_drop is not None:
            on_drop(payload, reason)
        return reason is None

    return is_eligible
