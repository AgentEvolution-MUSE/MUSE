"""In-process synchronization from the current Actor to the frozen Ref."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import torch


class StatefulModule(Protocol):
    def state_dict(self) -> Mapping[str, object]: ...

    def load_state_dict(
        self,
        state_dict: Mapping[str, object],
        strict: bool = True,
    ) -> object: ...


def sync_module_state(
    actor_module: StatefulModule,
    reference_module: StatefulModule,
) -> None:
    """Copy matching local/sharded Actor state into Ref without checkpoint I/O."""
    actor_state = actor_module.state_dict()
    reference_state = reference_module.state_dict()
    actor_keys = tuple(actor_state)
    reference_keys = tuple(reference_state)
    if actor_keys != reference_keys:
        raise RuntimeError(
            "Actor and Ref state keys differ; in-memory Ref refresh is unsafe"
        )
    for key in actor_keys:
        actor_shape = getattr(actor_state[key], "shape", None)
        reference_shape = getattr(reference_state[key], "shape", None)
        if actor_shape != reference_shape:
            raise RuntimeError(
                f"Actor and Ref state shape differs for {key!r}: "
                f"{actor_shape} != {reference_shape}"
            )
    with torch.no_grad():
        reference_module.load_state_dict(actor_state, strict=True)

