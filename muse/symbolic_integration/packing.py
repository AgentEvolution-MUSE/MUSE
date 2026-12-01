"""Atomic prompt packing for symbolic assets."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .models import RagCandidate, RagDrop


def pack_complete_blocks(
    selected: Sequence[RagCandidate],
    *,
    render_block: Callable[[RagCandidate], str],
    prefix: str,
    suffix: str,
    count_tokens: Callable[[str], int],
    max_tokens: int | None,
    max_chars: int | None,
) -> tuple[str, list[RagCandidate], list[RagDrop]]:
    """Pack only complete asset blocks within token and character budgets."""
    blocks: list[str] = []
    emitted: list[RagCandidate] = []
    dropped: list[RagDrop] = []

    for item in selected:
        block = render_block(item).strip()
        if not block:
            dropped.append(
                RagDrop(item.asset_type, item.asset_id, "format", "empty block")
            )
            continue
        tentative_blocks = blocks + [block]
        tentative = "\n".join([prefix, *tentative_blocks, suffix]).strip()
        if max_tokens is not None and count_tokens(tentative) > max_tokens:
            dropped.append(
                RagDrop(
                    item.asset_type,
                    item.asset_id,
                    "token_budget",
                    "complete block does not fit",
                )
            )
            continue
        if max_chars is not None and len(tentative) > max_chars:
            dropped.append(
                RagDrop(
                    item.asset_type,
                    item.asset_id,
                    "char_budget",
                    "complete block does not fit",
                )
            )
            continue
        blocks = tentative_blocks
        emitted.append(item)

    if not emitted:
        return "", [], dropped
    return "\n".join([prefix, *blocks, suffix]).strip(), emitted, dropped
