"""Small boundary helpers for vERL PPO fused-kernel configuration."""

from typing import Any, Dict, Mapping

import torch
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData


VALID_FUSED_KERNEL_BACKENDS = frozenset({"torch", "triton"})


def build_fused_model_overrides(actor_config: Mapping[str, Any]) -> Dict[str, Any]:
    """Build validated model-level fused-kernel overrides from MUSE actor config."""
    use_fused_kernels = bool(actor_config.get("use_fused_kernels", False))
    raw_options = actor_config.get("fused_kernel_options") or {}
    fused_kernel_options = dict(raw_options)
    fused_kernel_options.setdefault("impl_backend", "torch")

    if use_fused_kernels:
        backend = fused_kernel_options["impl_backend"]
        if backend not in VALID_FUSED_KERNEL_BACKENDS:
            raise ValueError(
                "training.actor.fused_kernel_options.impl_backend must be one of "
                f"{sorted(VALID_FUSED_KERNEL_BACKENDS)} when use_fused_kernels=true; "
                f"got {backend!r}"
            )
        if bool(actor_config.get("calculate_sum_pi_squared", False)):
            raise ValueError(
                "training.actor.calculate_sum_pi_squared=true is incompatible with "
                "use_fused_kernels=true because fused kernels do not materialize full logits"
            )

    return {
        "use_fused_kernels": use_fused_kernels,
        "fused_kernel_options": fused_kernel_options,
    }


def assign_ppo_temperature(
    batch_td: TensorDict,
    temperature: float,
    use_fused_kernels: bool,
) -> None:
    """Inject the temperature representation expected by the selected vERL path."""
    value = float(temperature)
    if use_fused_kernels:
        batch_td["temperature"] = NonTensorData(value)
        return

    batch_size = int(batch_td.batch_size[0])
    batch_td["temperature"] = torch.full(
        (batch_size,),
        value,
        dtype=torch.float32,
        device=batch_td["input_ids"].device,
    )
