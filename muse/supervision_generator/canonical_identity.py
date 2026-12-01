"""Stable identity helpers shared by canonical SG stages."""

from __future__ import annotations

import hashlib
import unicodedata


def normalize_canonical_query(query: str) -> str:
    """Normalize presentation-only differences before deriving identity."""
    normalized = unicodedata.normalize("NFKC", str(query or ""))
    return " ".join(normalized.strip().split())


def canonical_query_hash(query: str) -> str:
    """Return a compact deterministic hash for a canonical task query."""
    normalized = normalize_canonical_query(query)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


def build_synthetic_task_id(
    source_task_id: str,
    canonical_query: str,
) -> str:
    """Build the stable semantic identity used by SG and replay."""
    source = str(source_task_id or "unknown")
    return f"synth_{source}_{canonical_query_hash(canonical_query)}"
