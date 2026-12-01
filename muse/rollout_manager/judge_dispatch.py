"""Method-aware dispatch for asynchronous outcome judge requests."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping


def _normalize_request(request: Any) -> Dict[str, Any] | None:
    if isinstance(request, (tuple, list)) and len(request) == 3:
        return {
            "uid": request[0],
            "method": "direct",
            "messages": request[1],
            "sampling_params": request[2],
        }
    if not isinstance(request, Mapping):
        return None
    uid = request.get("uid")
    messages = request.get("messages")
    if uid is None or not isinstance(messages, list):
        return None
    normalized = dict(request)
    normalized.setdefault("method", "direct")
    return normalized


def dispatch_judge_requests(
    agent: Any,
    requests: Iterable[Any],
) -> Dict[str, Any]:
    """Dispatch direct and choice requests without mixing inference APIs."""
    normalized = [
        item
        for item in (_normalize_request(request) for request in requests)
        if item is not None
    ]
    results: Dict[str, Any] = {}
    direct = [item for item in normalized if item["method"] == "direct"]
    choice = [
        item for item in normalized if item["method"] == "choice_logits"
    ]

    if direct:
        outputs = agent.batch_inference(
            [item["messages"] for item in direct],
            direct[0].get("sampling_params"),
            temperature=0,
        )
        for item, output in zip(direct, outputs):
            results[str(item["uid"])] = output

    if choice:
        first = choice[0]
        outputs = agent.batch_choice_logprobs(
            [item["messages"] for item in choice],
            choices=list(first.get("choices", [])),
            sampling_params=first.get("sampling_params"),
            assistant_prefill=first.get("assistant_prefill"),
        )
        for item, output in zip(choice, outputs):
            results[str(item["uid"])] = output

    return results
