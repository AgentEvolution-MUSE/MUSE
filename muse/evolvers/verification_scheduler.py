"""Deterministic planning for shared A/B verification controls."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ControlKey:
    module_type: str
    task_id: str
    model_revision: str
    asset_revision: str
    temperature: float
    repetition_seed: int


@dataclass(frozen=True)
class VerificationCase:
    candidate_id: str
    module_type: str
    task_id: str
    model_revision: str
    asset_revision: str
    temperature: float


@dataclass(frozen=True)
class PlannedVerification:
    control_key: ControlKey
    candidate_ids: tuple[str, ...]
    is_control: bool
    repetition_seed: int


class VerificationScheduler:
    """Share only Controls whose full execution identity is identical."""

    def plan(
        self,
        cases: Iterable[VerificationCase],
        repetition_seeds: Sequence[int],
    ) -> list[PlannedVerification]:
        cases = list(cases)
        requests: list[PlannedVerification] = []

        for repetition_seed in repetition_seeds:
            grouped: dict[ControlKey, list[str]] = {}
            keys_by_candidate: list[tuple[VerificationCase, ControlKey]] = []
            for case in cases:
                key = ControlKey(
                    case.module_type,
                    case.task_id,
                    case.model_revision,
                    case.asset_revision,
                    case.temperature,
                    repetition_seed,
                )
                grouped.setdefault(key, []).append(case.candidate_id)
                keys_by_candidate.append((case, key))

            for key, candidate_ids in grouped.items():
                requests.append(
                    PlannedVerification(
                        control_key=key,
                        candidate_ids=tuple(candidate_ids),
                        is_control=True,
                        repetition_seed=repetition_seed,
                    )
                )

            for case, key in keys_by_candidate:
                requests.append(
                    PlannedVerification(
                        control_key=key,
                        candidate_ids=(case.candidate_id,),
                        is_control=False,
                        repetition_seed=repetition_seed,
                    )
                )

        return requests


def stable_asset_revision(assets: object) -> str:
    """Return a content revision that is stable across deep copies."""

    def normalize(value: object) -> object:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, dict):
            return {
                str(key): normalize(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            }
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, set):
            normalized = [normalize(item) for item in value]
            return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True))
        if hasattr(value, "__dict__"):
            return {
                "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
                "state": normalize(vars(value)),
            }
        return {
            "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": str(value),
        }

    payload = json.dumps(
        normalize(assets),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def share_verification_controls(
    task_infos: Iterable[dict],
    *,
    module_type: str,
    model_revision: str,
    temperature: float,
) -> list[dict]:
    """Collapse equivalent Control task dictionaries in stable input order."""
    shared: dict[ControlKey, dict] = {}
    planned: list[dict] = []
    for info in task_infos:
        candidate_refs = info.get("candidate_refs")
        if candidate_refs is None:
            candidate_ref = info.get("candidate_ref")
            candidate_refs = [] if candidate_ref is None else [candidate_ref]
        info["candidate_refs"] = candidate_refs
        if not info.get("is_control"):
            planned.append(info)
            continue
        key = ControlKey(
            module_type=module_type,
            task_id=str(info.get("env_task_id", info.get("task_id"))),
            model_revision=str(model_revision),
            asset_revision=str(
                info.get("asset_revision")
                or stable_asset_revision(
                    {
                        "assets": info.get("static_assets"),
                        "query": getattr(
                            info.get("task_obj"), "query", None
                        ),
                    }
                )
            ),
            temperature=float(temperature),
            repetition_seed=int(info.get("rollout_id", 0)),
        )
        existing = shared.get(key)
        if existing is None:
            shared[key] = info
            planned.append(info)
        else:
            existing["candidate_refs"].extend(candidate_refs)
    return planned
