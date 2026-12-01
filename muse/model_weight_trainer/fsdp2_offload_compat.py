"""Compatibility for exporting FSDP2 CPU-offloaded weights to vLLM."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from threading import RLock
from collections.abc import Iterable, Iterator
from typing import Callable, Protocol, cast


WeightItem = tuple[str, object]
WeightExportResult = tuple[Iterable[WeightItem], object | None]


class _StateDictModule(Protocol):
    def state_dict(self, *args: object, **kwargs: object) -> object: ...

    def parameters(self) -> Iterable[object]: ...

    def to(self, device: str) -> object: ...


class _WeightExportEngine(Protocol):
    module: _StateDictModule
    get_per_tensor_param: Callable[..., object]


class _FSDPState(Protocol):
    def _lazy_init(self) -> None: ...


StateGetter = Callable[[_StateDictModule], _FSDPState | None]
TargetDeviceGetter = Callable[[], object]
_EXPORT_PATCH_LOCK = RLock()


def _non_cpu_parameter_count(module: _StateDictModule) -> int:
    return sum(
        1
        for parameter in module.parameters()
        if getattr(getattr(parameter, "device", None), "type", None) != "cpu"
    )


def _assert_cpu_residency(module: _StateDictModule, *, stage: str) -> None:
    non_cpu_count = _non_cpu_parameter_count(module)
    if non_cpu_count:
        raise RuntimeError(
            "FSDP2 weight export changed Actor residency "
            f"during {stage}: {non_cpu_count} parameter(s) are no longer on CPU"
        )


def _callable_globals(callable_object: Callable[..., object]) -> dict[str, object]:
    function = getattr(callable_object, "__func__", callable_object)
    globals_dict = getattr(function, "__globals__", None)
    return globals_dict if isinstance(globals_dict, dict) else {}


@contextmanager
def _suppress_legacy_whole_model_staging(
    export_globals: dict[str, object],
) -> Iterator[None]:
    suppressed_helpers: dict[str, object] = {}
    for helper_name in (
        "load_fsdp_model_to_gpu",
        "offload_fsdp_model_to_cpu",
    ):
        if helper_name in export_globals:
            suppressed_helpers[helper_name] = export_globals[helper_name]
            export_globals[helper_name] = lambda *_args, **_kwargs: None
    try:
        yield
    finally:
        export_globals.update(suppressed_helpers)


def initialize_fsdp2_cpu_offload_state(
    engine: _WeightExportEngine,
    *,
    enabled: bool,
    state_getter: StateGetter | None = None,
) -> bool:
    """Finalize FSDP2 CPU-offload state before the first vLLM export.

    FSDP2 normally delays root-state initialization until the first forward.
    MUSE exports Actor weights to vLLM before that forward. Older VERL/PyTorch
    combinations may leave a subset of managed parameters on CUDA during model
    construction or export, which makes the later lazy-init fail. Normalize the
    one-time post-build state to CPU, then initialize FSDP while that invariant
    still holds. Subsequent exports only stage copies for vLLM.
    """
    if not enabled:
        return False

    module = engine.module
    if _non_cpu_parameter_count(module):
        module.to("cpu")
    non_cpu_count = _non_cpu_parameter_count(module)
    if non_cpu_count:
        raise RuntimeError(
            "FSDP2 CPU offload initialization could not place all Actor "
            f"parameters on CPU ({non_cpu_count} remain elsewhere)"
        )

    if state_getter is None:
        try:
            from torch.distributed.fsdp._fully_shard._fsdp_state import (
                _get_module_fsdp_state,
            )
        except ImportError as exc:
            raise RuntimeError(
                "This PyTorch build does not expose the FSDP2 state required "
                "for pre-export CPU-offload initialization"
            ) from exc
        state_getter = _get_module_fsdp_state

    state = state_getter(module)
    if state is None:
        raise RuntimeError(
            "FSDP2 CPU offload is enabled, but the Actor root has no FSDP2 state"
        )
    state._lazy_init()
    return True


def install_fsdp2_offload_weight_export_compat(
    engine: _WeightExportEngine,
    *,
    enabled: bool,
    target_device_getter: TargetDeviceGetter | None = None,
) -> bool:
    """Avoid ``detach()`` while an offload policy exposes DTensor references.

    Some VERL/PyTorch combinations call ``module.state_dict()`` while FSDP2's
    CPUOffloadPolicy owns tensor placement. The default ``keep_vars=False``
    detaches every parameter and can reject the DTensor's CPU device metadata
    paired with CUDA-backed storage. VERL only needs live references before it
    stages each shard for ``update_weights``, so ``keep_vars=True`` preserves
    the intended export without moving the complete model.
    """
    if not enabled:
        return False
    if bool(getattr(engine, "_muse_fsdp2_offload_export_compat", False)):
        return False

    module = engine.module
    original_export = engine.get_per_tensor_param
    # Newer VERL checks this marker and skips whole-model staging. Keep it set
    # for every later update_weights call, not only while this wrapper runs.
    setattr(engine, "_uses_fsdp2_cpu_offload_policy", True)

    @wraps(original_export)
    def export_with_live_state(*args: object, **kwargs: object) -> object:
        with _EXPORT_PATCH_LOCK:
            _assert_cpu_residency(module, stage="pre-export validation")
            original_state_dict = module.state_dict
            instance_attributes = vars(module)
            had_instance_override = "state_dict" in instance_attributes
            prior_instance_override = instance_attributes.get("state_dict")
            export_globals = _callable_globals(original_export)

            def state_dict_with_live_tensors(
                *state_args: object,
                **state_kwargs: object,
            ) -> object:
                state_kwargs["keep_vars"] = True
                return original_state_dict(*state_args, **state_kwargs)

            object.__setattr__(module, "state_dict", state_dict_with_live_tensors)
            try:
                # Older VERL stages the complete FSDP model when the first
                # parameter is on CPU. With CPUOffloadPolicy this is both
                # unnecessary and unsafe: it leaves managed DTensors split
                # across CPU and CUDA. Newer VERL skips this path using the
                # marker above; suppress the two legacy globals as a bounded
                # compatibility fallback.
                with _suppress_legacy_whole_model_staging(export_globals):
                    result = cast(
                        WeightExportResult,
                        original_export(*args, **kwargs),
                    )
            finally:
                if had_instance_override:
                    object.__setattr__(
                        module,
                        "state_dict",
                        prior_instance_override,
                    )
                else:
                    object.__delattr__(module, "state_dict")

            _assert_cpu_residency(module, stage="weight collection")

            per_tensor_params, peft_config = result
            resolved_target_device: list[object] = []

            def stage_plain_cpu_tensor(tensor: object) -> object:
                device_type = getattr(
                    getattr(tensor, "device", None),
                    "type",
                    None,
                )
                if device_type != "cpu":
                    return tensor
                if not resolved_target_device:
                    if target_device_getter is None:
                        from verl.utils.device import get_device_id

                        resolved_target_device.append(get_device_id())
                    else:
                        resolved_target_device.append(target_device_getter())
                to_device = getattr(tensor, "to", None)
                if not callable(to_device):
                    raise RuntimeError(
                        "CPU weight export item does not support GPU staging"
                    )
                staged = to_device(
                    resolved_target_device[0],
                    non_blocking=True,
                )
                if (
                    getattr(getattr(staged, "device", None), "type", None)
                    == "cpu"
                ):
                    raise RuntimeError(
                        "Weight export item remained on CPU after GPU staging"
                    )
                return staged

            def detached_params() -> Iterator[WeightItem]:
                iterator = iter(per_tensor_params)
                while True:
                    with _EXPORT_PATCH_LOCK:
                        with _suppress_legacy_whole_model_staging(export_globals):
                            try:
                                name, tensor = next(iterator)
                            except StopIteration:
                                break
                    tensor = stage_plain_cpu_tensor(tensor)
                    detach = getattr(tensor, "detach", None)
                    yield name, detach() if callable(detach) else tensor
                _assert_cpu_residency(module, stage="per-tensor materialization")

            return detached_params(), peft_config

    engine.get_per_tensor_param = export_with_live_state
    setattr(engine, "_muse_fsdp2_offload_export_compat", True)
    return True
