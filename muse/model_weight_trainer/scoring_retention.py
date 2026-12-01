"""Retain completed scoring requests only within one bounded recovery phase."""
from contextlib import contextmanager
from copy import deepcopy
import asyncio
import hashlib
from functools import wraps


@contextmanager
def retain_scoring_results(calculator):
    if calculator is None:
        yield
        return
    previous = getattr(calculator, '_retained_scoring_results', None)
    calculator._retained_scoring_results = {}
    try:
        yield
    finally:
        calculator._retained_scoring_results = previous


async def retained_call(calculator, stage, request, invoke):
    cache = getattr(calculator, '_retained_scoring_results', None)
    if cache is None:
        return await invoke()
    # Include position AND content: equal prompts from different samples are independent.
    key = (stage, request.global_index, request.prefix_count,
           hashlib.sha256(repr(request).encode('utf-8')).digest())
    if key in cache:
        result = deepcopy(cache[key])
        # Rebuild invalidates replica addresses, but the saved analysis tokens can
        # still be prefetched on any fresh replica without regenerating analysis.
        for item in result if isinstance(result, list) else []:
            if isinstance(item, dict) and item.get('cache_server_id'):
                item['cache_replay_after_recovery'] = True
        return result
    result = await invoke()
    cache[key] = deepcopy(result)
    return result


def retain_request_outputs(method):
    """Keep each completed backend attempt, including format-repair predecessors."""
    @wraps(method)
    async def wrapped(calculator, requests, **kwargs):
        if getattr(calculator, '_retained_scoring_results', None) is None:
            return await method(calculator, requests, **kwargs)

        async def one(request):
            output = await retained_call(
                calculator, (method.__name__, repr(sorted(kwargs.items()))), request,
                lambda: method(calculator, [request], **kwargs))
            if len(output) != 1:
                raise RuntimeError('Scoring result cardinality mismatch')
            return output[0]

        return await gather_scoring_calls(one(request) for request in requests)
    return wrapped


async def gather_scoring_calls(calls):
    """Join/cancel siblings before the driver is allowed to rebuild the engine."""
    tasks = [asyncio.create_task(call) for call in calls]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
