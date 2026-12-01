"""Identify dead inference runtimes without importing Ray or vLLM on the driver."""
from __future__ import annotations

from muse.rollout_runtime.contracts import RolloutInfrastructureError


class InferenceTransportError(RuntimeError):
    """An inference endpoint refused or broke its backend connection."""


def requires_inference_restart(error: BaseException) -> bool:
    """Only systemic inference failures qualify, never arbitrary model/config errors.

    Ray may expose the original exception through ``cause`` instead of Python's
    exception chaining, or construct a dual exception subclass. Inspect both.
    """
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, InferenceTransportError):
            return True
        if isinstance(current, RolloutInfrastructureError):
            return current.failure_kind == "inference"
        for cls in type(current).__mro__:
            if (cls.__module__.startswith("vllm.")
                    and cls.__name__ in {"EngineDeadError", "AsyncEngineDeadError"}):
                return True
            if (cls.__module__ == "ray.exceptions"
                    and cls.__name__ in {"RayActorError", "ActorDiedError", "ActorUnavailableError",
                                         "WorkerCrashedError", "LocalRayletDiedError"}):
                return True
        if isinstance(current, TimeoutError):
            message = str(current)
            if message.startswith("RPC call to ") and message.endswith(" timed out."):
                return True
        cause = getattr(current, "cause", None)
        if isinstance(cause, BaseException):
            pending.append(cause)
        chained = current.__cause__
        if chained is None and not current.__suppress_context__:
            chained = current.__context__
        if isinstance(chained, BaseException):
            pending.append(chained)
    return False
