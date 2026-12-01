"""Bounded caches shared by repeated TaskFilter validation stages."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from typing import Callable, Mapping, Sequence, TypeVar, cast


ValidationMessage = Mapping[str, object]
ReplayEvidence = dict[str, object]
EvidenceBuilder = Callable[[Sequence[ValidationMessage]], ReplayEvidence]
DerivedValue = TypeVar("DerivedValue")


class ValidationWorkspace:
    """Cache immutable derived evidence by trajectory content digest."""

    def __init__(self, *, max_entries: int = 512) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be greater than zero")
        self.max_entries = max_entries
        self._evidence: OrderedDict[str, ReplayEvidence] = OrderedDict()
        self._derived_text: OrderedDict[str, object] = OrderedDict()

    @property
    def evidence_cache_size(self) -> int:
        return len(self._evidence)

    def replay_evidence(
        self,
        messages: Sequence[ValidationMessage],
        *,
        grounded: bool,
        builder: EvidenceBuilder,
    ) -> ReplayEvidence:
        key = f"{int(grounded)}:{self.trajectory_digest(messages)}"
        cached = self._evidence.get(key)
        if cached is not None:
            self._evidence.move_to_end(key)
            return cached
        evidence = builder(messages)
        self._evidence[key] = evidence
        self._evidence.move_to_end(key)
        while len(self._evidence) > self.max_entries:
            self._evidence.popitem(last=False)
        return evidence

    def derived_text(
        self,
        kind: str,
        text: str,
        *,
        builder: Callable[[str], DerivedValue],
    ) -> DerivedValue:
        """Cache immutable parsing results for repeated candidate text."""
        digest = hashlib.sha256(str(text).encode("utf-8")).hexdigest()
        key = f"{kind}:{digest}"
        if key in self._derived_text:
            self._derived_text.move_to_end(key)
            return cast(DerivedValue, self._derived_text[key])
        value = builder(text)
        self._derived_text[key] = value
        self._derived_text.move_to_end(key)
        while len(self._derived_text) > self.max_entries:
            self._derived_text.popitem(last=False)
        return value

    @staticmethod
    def trajectory_digest(messages: Sequence[ValidationMessage]) -> str:
        payload = [
            {
                "role": str(message.get("role", "")),
                "content": str(message.get("content", "")),
            }
            for message in messages
            if isinstance(message, Mapping)
        ]
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
