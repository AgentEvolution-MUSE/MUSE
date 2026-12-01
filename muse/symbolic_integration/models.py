"""Typed candidates and audit traces for symbolic context delivery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


ASSET_TYPES = frozenset({"experience", "principle", "tool"})


@dataclass
class RagCandidate:
    asset_type: str
    asset_id: str
    text: str
    payload: Any
    relevance: float = 0.0
    quality: float = 0.0
    estimated_tokens: int = 0
    eligibility_score: float = 0.0
    ranking_score: float = 0.0
    embedding_score: float = 0.0
    eligibility_passed: bool | None = None
    score_source: str = "embedding"
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_text: str | None = None

    def __post_init__(self) -> None:
        if self.asset_type not in ASSET_TYPES:
            raise ValueError(f"unsupported symbolic asset type: {self.asset_type!r}")
        if not self.asset_id:
            raise ValueError("symbolic asset_id must be non-empty")

    def text_for_retrieval(self) -> str:
        """Return the selector-facing text without changing agent rendering."""
        return self.retrieval_text or self.text


@dataclass(frozen=True)
class RagDrop:
    asset_type: str
    asset_id: str
    stage: str
    reason: str


@dataclass
class RagTrace:
    retrieved: list[RagCandidate] = field(default_factory=list)
    eligible: list[RagCandidate] = field(default_factory=list)
    reserved: list[RagCandidate] = field(default_factory=list)
    selected: list[RagCandidate] = field(default_factory=list)
    emitted: list[RagCandidate] = field(default_factory=list)
    used: list[RagCandidate] = field(default_factory=list)
    dropped: list[RagDrop] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def drop_reasons(self) -> dict[str, str]:
        return {
            f"{item.asset_type}:{item.asset_id}": f"{item.stage}:{item.reason}"
            for item in self.dropped
        }

    def stage_records(self) -> dict[str, Any]:
        """Serialize delivery scores without exposing heavyweight payload objects."""
        def serialize(item: RagCandidate) -> dict[str, Any]:
            return {
                "asset_type": item.asset_type,
                "asset_id": item.asset_id,
                "eligibility_score": float(item.eligibility_score),
                "ranking_score": float(item.ranking_score),
                "embedding_score": float(item.embedding_score),
                "quality_score": float(item.quality),
                "eligibility_passed": item.eligibility_passed,
                "score_source": item.score_source,
                "text": item.text,
                "retrieval_text": item.text_for_retrieval(),
                "metadata": dict(item.metadata),
            }

        records = {
            stage: [serialize(item) for item in getattr(self, stage)]
            for stage in (
                "retrieved",
                "eligible",
                "reserved",
                "selected",
                "emitted",
                "used",
            )
        }
        records["metadata"] = dict(self.metadata)
        return records


@dataclass
class DynamicPromptResult:
    rag_message: str
    trace: RagTrace

    def emitted_ids(self, asset_type: str) -> list[str]:
        if asset_type not in ASSET_TYPES:
            raise ValueError(f"unsupported symbolic asset type: {asset_type!r}")
        return [
            item.asset_id
            for item in self.trace.emitted
            if item.asset_type == asset_type
        ]
