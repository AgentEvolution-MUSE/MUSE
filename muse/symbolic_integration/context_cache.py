from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class KnowledgeRevision:
    experience: int
    principle: int
    toolset: int


@dataclass(frozen=True)
class SymbolicContextKey:
    query_hash: str
    revision: KnowledgeRevision
    rag_config_hash: str
    env_type: str
    provenance_fingerprint: str = ""

    @classmethod
    def from_values(
        cls,
        *,
        query: str,
        revision: KnowledgeRevision,
        rag_config: Any,
        env_type: str,
        provenance_fingerprint: str = "",
    ) -> "SymbolicContextKey":
        return cls(
            query_hash=_stable_hash(str(query or "").strip()),
            revision=revision,
            rag_config_hash=_stable_hash(rag_config),
            env_type=str(env_type or ""),
            provenance_fingerprint=str(provenance_fingerprint or ""),
        )


class SymbolicContextCache:
    """Thread-safe, single-flight LRU for immutable symbolic snapshots."""

    def __init__(self, max_entries: int = 256):
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.max_entries = int(max_entries)
        self._values: OrderedDict[SymbolicContextKey, Any] = OrderedDict()
        self._inflight: dict[tuple[int, SymbolicContextKey], Future] = {}
        self._lock = threading.Lock()
        self._epoch = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()
            self._epoch += 1

    def get_or_build(
        self,
        key: SymbolicContextKey,
        builder: Callable[[], Any],
    ) -> Any:
        creator = False
        with self._lock:
            if key in self._values:
                value = self._values.pop(key)
                self._values[key] = value
                return copy.deepcopy(value)
            epoch = self._epoch
            inflight_key = (epoch, key)
            future = self._inflight.get(inflight_key)
            if future is None:
                future = Future()
                self._inflight[inflight_key] = future
                creator = True

        if not creator:
            return copy.deepcopy(future.result())

        try:
            value = builder()
            stored = copy.deepcopy(value)
            with self._lock:
                if epoch == self._epoch:
                    self._values[key] = stored
                    self._values.move_to_end(key)
                    while len(self._values) > self.max_entries:
                        self._values.popitem(last=False)
                self._inflight.pop(inflight_key, None)
            future.set_result(stored)
            return copy.deepcopy(stored)
        except BaseException as exc:
            with self._lock:
                self._inflight.pop(inflight_key, None)
            future.set_exception(exc)
            raise
