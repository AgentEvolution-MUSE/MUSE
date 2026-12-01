"""Dependency-light type aliases for MUSE framework boundaries.

The ``*Ref`` aliases deliberately retain ``Any`` at plugin/lazy-loading
boundaries while naming the concrete MUSE type for IDE navigation.  Stable
internal code should prefer the concrete class or a Protocol directly.
"""

from __future__ import annotations

from typing import (
    Any,
    Awaitable,
    Mapping,
    Protocol,
    Sequence,
    TYPE_CHECKING,
    TypeAlias,
    TypedDict,
    Union,
)

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import PreTrainedTokenizerBase
    from vllm import SamplingParams

    from env_service.env_client import EnvClient

    from muse.agents.base_agent import MUSEAgent
    from muse.core.artifact_writer import ArtifactWriter
    from muse.core.evolution_engine import MUSEEvolutionEngine
    from muse.core.model_runtime_coordinator import ModelRuntimeCoordinator
    from muse.env_manager.env_manager import MUSEEnvironmentManager
    from muse.functional_toolset.functional_toolset_manager import ToolFunction
    from muse.evolvers.rollout_service import EvolutionRolloutService
    from muse.legacy.schema.task import Task
    from muse.rollout_manager.base import BaseRolloutManager
    from muse.symbolic_integration.symbolic_integration_manager import (
        SymbolicIntegrationManager,
    )
    from muse.supervision_generator.explorer import Explorer
    from muse.supervision_generator.supervision_generation_manager import (
        SupervisionGenerationManager,
    )
    from muse.tracker.base_tracker import BaseTracker
    from muse.model_weight_trainer.base import MUSEModelWeightTrainer


JsonScalar: TypeAlias = Union[None, bool, int, float, str]
JsonValue: TypeAlias = Union[
    JsonScalar,
    list["JsonValue"],
    dict[str, "JsonValue"],
]
JsonObject: TypeAlias = dict[str, JsonValue]
ConfigMapping: TypeAlias = Mapping[str, Any]
ChatMessage: TypeAlias = Mapping[str, Union[Any, JsonValue]]
PromptRef: TypeAlias = Union[
    Any,
    str,
    Sequence[int],
    Sequence[ChatMessage],
]
InferenceOutputRef: TypeAlias = Union[Any, str, Exception]
InferenceResultRef: TypeAlias = Union[
    Any,
    InferenceOutputRef,
    list[InferenceOutputRef],
    tuple[int, InferenceOutputRef],
    None,
]
AwaitableInferenceRef: TypeAlias = Union[Any, Awaitable[InferenceResultRef]]
InferenceOptionValue: TypeAlias = Union[Any, JsonValue]
RequestMetadata: TypeAlias = Mapping[str, Any]


class ExperienceRecord(TypedDict, total=False):
    experience_id: str
    source_task_id: str
    experience_type: str
    environment: str
    when_to_use: str
    content: str
    score: float
    frequency: float


class PrincipleRecord(TypedDict, total=False):
    principle_id: str
    text: str
    source_task_id: str
    score: float
    frequency: float


EvolutionCandidateRef: TypeAlias = Union[
    Any,
    ExperienceRecord,
    PrincipleRecord,
    "ToolFunction",
]
TaskInfoRecord: TypeAlias = dict[str, Union[Any, JsonValue, "TaskRef"]]


class LoggerLike(Protocol):
    def debug(self, message: object, *args: object, **kwargs: object) -> object: ...
    def info(self, message: object, *args: object, **kwargs: object) -> object: ...
    def warning(self, message: object, *args: object, **kwargs: object) -> object: ...
    def error(self, message: object, *args: object, **kwargs: object) -> object: ...


class ProgressBarLike(Protocol):
    def update(self, amount: int = 1) -> object: ...
    def set_postfix(self, values: Mapping[str, object]) -> object: ...


class InferenceBridge(Protocol):
    def generate(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        **options: InferenceOptionValue,
    ) -> list[InferenceOutputRef]: ...
    async def async_generate(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        **options: InferenceOptionValue,
    ) -> list[InferenceOutputRef]: ...
    def iter_completed(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        **options: InferenceOptionValue,
    ) -> AwaitableInferenceRef: ...
    def run_sync(
        self, coroutine: AwaitableInferenceRef
    ) -> InferenceResultRef: ...
    def offload(self) -> None: ...
    def reload(self, model_path: str | None = None) -> None: ...
    def close(self) -> None: ...


MUSEAgentRef: TypeAlias = Union[Any, "MUSEAgent"]
EnvironmentManagerRef: TypeAlias = Union[Any, "MUSEEnvironmentManager"]
EnvClientRef: TypeAlias = Union[Any, "EnvClient"]
RolloutManagerRef: TypeAlias = Union[
    Any,
    "AsyncRolloutManager",
    "BaseRolloutManager",
]
TrainerRef: TypeAlias = Union[Any, "MUSEModelWeightTrainer"]
EvolutionEngineRef: TypeAlias = Union[Any, "MUSEEvolutionEngine"]
ModelRuntimeCoordinatorRef: TypeAlias = Union[Any, "ModelRuntimeCoordinator"]
EvolutionRolloutServiceRef: TypeAlias = Union[Any, "EvolutionRolloutService"]
ArtifactWriterRef: TypeAlias = Union[Any, "ArtifactWriter"]
TrackerRef: TypeAlias = Union[Any, "BaseTracker"]
TaskRef: TypeAlias = Union[Any, "Task"]
SamplingParamsRef: TypeAlias = Union[Any, "SamplingParams"]
TokenizerRef: TypeAlias = Union[Any, "PreTrainedTokenizerBase"]
DatasetRef: TypeAlias = Union[Any, "Dataset"]
SymbolicIntegrationManagerRef: TypeAlias = Union[
    Any,
    "SymbolicIntegrationManager",
]
SupervisionGenerationManagerRef: TypeAlias = Union[
    Any,
    "SupervisionGenerationManager",
]
ExplorerRef: TypeAlias = Union[Any, "Explorer"]
InferenceBridgeRef: TypeAlias = Union[Any, InferenceBridge]
LoggerRef: TypeAlias = Union[Any, LoggerLike]
ProgressBarRef: TypeAlias = Union[Any, ProgressBarLike]
EnvironmentStateRef: TypeAlias = Union[
    Any,
    Sequence[ChatMessage],
    Mapping[str, JsonValue],
]
ActionRef: TypeAlias = Union[Any, str, ChatMessage]
RolloutRecord: TypeAlias = dict[
    str,
    Union[Any, JsonValue, TaskRef, Sequence[ChatMessage]],
]
