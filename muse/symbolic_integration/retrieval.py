"""Shared retrieval primitives for symbolic assets."""

from __future__ import annotations

from typing import Any, Callable


def retrieve_experiences_and_tools(
    query: str,
    experience_manager: Any,
    tool_manager: Any,
    *,
    experience_top_k: int,
    experience_rough_k: int,
    tool_top_k: int,
    experience_filter: Callable[[Any], bool] | None = None,
    tool_filter: Callable[[Any], bool] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Encode a query once and reuse it for both semantic indices."""
    query_embedding = experience_manager.encode_query(query)
    experiences = experience_manager.retrieve(
        query,
        top_k=experience_top_k,
        rough_k=experience_rough_k,
        query_embedding=query_embedding,
        candidate_filter=experience_filter,
    )
    tools = tool_manager.retrieve_relevant_tools(
        query,
        top_k=tool_top_k,
        query_embedding=query_embedding,
        candidate_filter=tool_filter,
    )
    return experiences, tools
