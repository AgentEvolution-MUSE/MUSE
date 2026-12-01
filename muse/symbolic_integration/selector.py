"""Type-aware soft-quota selection for symbolic RAG candidates."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Iterable, Mapping, Sequence

from .models import ASSET_TYPES, RagCandidate, RagDrop, RagTrace


_TYPE_ORDER = ("principle", "experience", "tool")


@dataclass
class _ScoredCandidate:
    item: RagCandidate
    vector: list[float]
    order: int


def _to_list(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _normalize(vector: Sequence[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0:
        return values
    return [value / norm for value in values]


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _encode(embed_model: Any, query: str, items: list[RagCandidate]):
    encoded = embed_model.encode(
        [query] + [item.text_for_retrieval() for item in items],
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    rows = _to_list(encoded)
    if not isinstance(rows, list) or len(rows) != len(items) + 1:
        raise ValueError("embedding model returned an unexpected shape")
    query_vector = _normalize(rows[0])
    item_vectors = [_normalize(row) for row in rows[1:]]
    return query_vector, item_vectors


def _mmr_order(
    pool: list[_ScoredCandidate],
    seed: list[_ScoredCandidate],
    lambda_mult: float,
) -> list[_ScoredCandidate]:
    remaining = list(pool)
    selected = list(seed)
    ordered: list[_ScoredCandidate] = []
    while remaining:
        def score(candidate: _ScoredCandidate) -> tuple[float, int]:
            diversity = max(
                (_dot(candidate.vector, chosen.vector) for chosen in selected),
                default=0.0,
            )
            value = (
                lambda_mult * candidate.item.ranking_score
                - (1.0 - lambda_mult) * diversity
            )
            return value, -candidate.order

        best = max(remaining, key=score)
        remaining.remove(best)
        selected.append(best)
        ordered.append(best)
    return ordered


def _validated_config(config: Mapping[str, Any]):
    total_budget = int(config.get("total_budget", 0))
    minimums = {
        kind: int(config.get("minimums", {}).get(kind, 0))
        for kind in _TYPE_ORDER
    }
    maximums = {
        kind: int(config.get("maximums", {}).get(kind, total_budget))
        for kind in _TYPE_ORDER
    }
    thresholds = {
        kind: float(config.get("thresholds", {}).get(kind, 0.0))
        for kind in _TYPE_ORDER
    }
    if total_budget < 0:
        raise ValueError("total_budget must be non-negative")
    if any(value < 0 for value in minimums.values()):
        raise ValueError("minimum quotas must be non-negative")
    if any(value < 0 for value in maximums.values()):
        raise ValueError("maximum quotas must be non-negative")
    if any(minimums[kind] > maximums[kind] for kind in _TYPE_ORDER):
        raise ValueError("minimum quota exceeds its type maximum")
    if sum(minimums.values()) > total_budget:
        raise ValueError("minimum quota sum exceeds total_budget")
    return (
        total_budget,
        minimums,
        maximums,
        thresholds,
        float(config.get("mmr_lambda", 0.85)),
    )


def select_candidates(
    query: str,
    candidates_by_type: Mapping[str, Sequence[RagCandidate]],
    embed_model: Any,
    config: Mapping[str, Any],
) -> RagTrace:
    """Reserve eligible per-type minima, then globally fill the item budget."""
    total_budget, minimums, maximums, thresholds, lambda_mult = (
        _validated_config(config)
    )
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("mmr_lambda must be in [0, 1]")

    flattened: list[RagCandidate] = []
    for kind in _TYPE_ORDER:
        for item in candidates_by_type.get(kind, ()):
            if item.asset_type != kind:
                raise ValueError(
                    f"candidate type mismatch: bucket={kind}, item={item.asset_type}"
                )
            flattened.append(item)
    unknown = set(candidates_by_type) - ASSET_TYPES
    if unknown:
        raise ValueError(f"unknown candidate buckets: {sorted(unknown)}")

    trace = RagTrace()
    if not flattened or not query.strip() or total_budget == 0:
        trace.retrieved = list(flattened)
        return trace

    query_vector, vectors = _encode(embed_model, query, flattened)
    scored: list[_ScoredCandidate] = []
    eligible_by_type = {kind: [] for kind in _TYPE_ORDER}
    for order, (original, vector) in enumerate(zip(flattened, vectors)):
        relevance = _dot(query_vector, vector)
        eligibility_is_explicit = original.eligibility_passed is not None
        eligibility_score = (
            original.eligibility_score
            if eligibility_is_explicit
            else relevance
        )
        if eligibility_is_explicit and original.asset_type == "experience":
            ranking_score = 0.7 * eligibility_score + 0.3 * relevance
        else:
            ranking_score = relevance
        item = replace(
            original,
            relevance=relevance,
            embedding_score=relevance,
            eligibility_score=eligibility_score,
            ranking_score=ranking_score,
            score_source=(
                original.score_source if eligibility_is_explicit else "embedding"
            ),
        )
        entry = _ScoredCandidate(item=item, vector=vector, order=order)
        scored.append(entry)
        trace.retrieved.append(item)
        is_eligible = (
            bool(original.eligibility_passed)
            if eligibility_is_explicit
            else relevance >= thresholds[item.asset_type]
        )
        if not is_eligible:
            reason = (
                f"explicit {item.score_source} eligibility rejected "
                f"at score {eligibility_score:.6f}"
                if eligibility_is_explicit
                else f"{relevance:.6f} < {thresholds[item.asset_type]:.6f}"
            )
            trace.dropped.append(
                RagDrop(
                    item.asset_type,
                    item.asset_id,
                    "relevance",
                    reason,
                )
            )
            continue
        trace.eligible.append(item)
        eligible_by_type[item.asset_type].append(entry)

    reserved_entries: list[_ScoredCandidate] = []
    remaining_entries: list[_ScoredCandidate] = []
    for kind in _TYPE_ORDER:
        ordered = _mmr_order(eligible_by_type[kind], [], lambda_mult)
        reserve_count = min(minimums[kind], maximums[kind], len(ordered))
        reserved_entries.extend(ordered[:reserve_count])
        remaining_entries.extend(ordered[reserve_count:])

    selected_entries = list(reserved_entries)
    counts = {
        kind: sum(entry.item.asset_type == kind for entry in selected_entries)
        for kind in _TYPE_ORDER
    }
    global_order = _mmr_order(remaining_entries, selected_entries, lambda_mult)
    for entry in global_order:
        if len(selected_entries) >= total_budget:
            break
        kind = entry.item.asset_type
        if counts[kind] >= maximums[kind]:
            continue
        selected_entries.append(entry)
        counts[kind] += 1

    trace.reserved = [entry.item for entry in reserved_entries]
    trace.selected = [entry.item for entry in selected_entries]
    selected_keys = {
        (entry.item.asset_type, entry.item.asset_id)
        for entry in selected_entries
    }
    for entry in scored:
        key = (entry.item.asset_type, entry.item.asset_id)
        if entry.item in trace.eligible and key not in selected_keys:
            trace.dropped.append(
                RagDrop(
                    entry.item.asset_type,
                    entry.item.asset_id,
                    "capacity",
                    "not selected within total/per-type budget",
                )
            )
    return trace


def refill_candidates(
    trace: RagTrace,
    config: Mapping[str, Any],
    *,
    query: str,
    embed_model: Any,
) -> RagTrace:
    """Refill post-filter holes with MMR diversity against surviving items."""
    total_budget, minimums, maximums, _, lambda_mult = _validated_config(config)
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("mmr_lambda must be in [0, 1]")
    selected_keys = {(item.asset_type, item.asset_id) for item in trace.selected}
    rejected_keys = {
        (drop.asset_type, drop.asset_id)
        for drop in trace.dropped
        if drop.stage in {
            "conflict",
            "semantic_dedup",
            "format",
        }
    }
    pool = [
        item
        for item in trace.eligible
        if (item.asset_type, item.asset_id) not in selected_keys | rejected_keys
    ]
    if not pool or len(trace.selected) >= total_budget:
        return trace

    embedded_items = [*trace.selected, *pool]
    _, vectors = _encode(embed_model, query, embedded_items)
    entries = [
        _ScoredCandidate(item=item, vector=vector, order=order)
        for order, (item, vector) in enumerate(zip(embedded_items, vectors))
    ]
    selected_entries = entries[: len(trace.selected)]
    pool_entries = entries[len(trace.selected) :]
    counts = {
        kind: sum(item.asset_type == kind for item in trace.selected)
        for kind in _TYPE_ORDER
    }

    def select_next(asset_type: str | None = None) -> _ScoredCandidate | None:
        candidates = [
            entry
            for entry in pool_entries
            if asset_type is None or entry.item.asset_type == asset_type
        ]
        if not candidates:
            return None
        return _mmr_order(candidates, selected_entries, lambda_mult)[0]

    def append(entry: _ScoredCandidate) -> None:
        pool_entries.remove(entry)
        selected_entries.append(entry)
        trace.selected.append(entry.item)
        counts[entry.item.asset_type] += 1

    for kind in _TYPE_ORDER:
        while counts[kind] < minimums[kind] and len(trace.selected) < total_budget:
            if counts[kind] >= maximums[kind]:
                break
            candidate = select_next(kind)
            if candidate is None:
                break
            append(candidate)

    while pool_entries and len(trace.selected) < total_budget:
        eligible_entries = [
            entry
            for entry in pool_entries
            if counts[entry.item.asset_type] < maximums[entry.item.asset_type]
        ]
        if not eligible_entries:
            break
        candidate = _mmr_order(
            eligible_entries,
            selected_entries,
            lambda_mult,
        )[0]
        append(candidate)

    revived_keys = {
        (item.asset_type, item.asset_id)
        for item in trace.selected
    } - selected_keys
    if revived_keys:
        trace.dropped = [
            drop
            for drop in trace.dropped
            if not (
                drop.stage == "capacity"
                and (drop.asset_type, drop.asset_id) in revived_keys
            )
        ]
    return trace
