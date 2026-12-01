from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping


@dataclass(frozen=True)
class PostRewriteQualityConfig:
    enabled: bool = False
    min_meaningful_actions: int = 3
    min_dependencies: int = 1
    contract_alignment_min_score: float = 0.90
    require_connected_business_graph: bool = False


@dataclass(frozen=True)
class JudgeBatchingConfig:
    enabled: bool = False
    alignment_batch_size: int = 16
    outcome_batch_size: int = 8
    rewrite_batch_size: int = 8
    min_batch_size: int = 1
    oom_backoff: bool = True


@dataclass(frozen=True)
class SupervisionGenerationQualityConfig:
    profile: str
    post_rewrite: PostRewriteQualityConfig
    judge_batching: JudgeBatchingConfig

    def snapshot(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_config(
        cls, env_type: str, supervision_generation: Mapping[str, Any]
    ) -> "SupervisionGenerationQualityConfig":
        profile = str(supervision_generation.get("quality_profile", "") or "")
        post_raw = _mapping(
            supervision_generation.get("post_rewrite_quality", {}),
            "supervision_generator.post_rewrite_quality",
        )
        batch_raw = _mapping(
            supervision_generation.get("judge_batching", {}),
            "supervision_generator.judge_batching",
        )
        connected_graph = post_raw.get(
            "require_connected_business_graph",
            False,
        )
        if not isinstance(connected_graph, bool):
            raise ValueError(
                "supervision_generator.post_rewrite_quality."
                "require_connected_business_graph must be a bool"
            )
        post = PostRewriteQualityConfig(
            enabled=bool(post_raw.get("enabled", False)),
            min_meaningful_actions=int(
                post_raw.get("min_meaningful_actions", 3)
            ),
            min_dependencies=int(post_raw.get("min_dependencies", 1)),
            contract_alignment_min_score=float(
                post_raw.get("contract_alignment_min_score", 0.90)
            ),
            require_connected_business_graph=connected_graph,
        )
        batching = JudgeBatchingConfig(
            enabled=bool(batch_raw.get("enabled", False)),
            alignment_batch_size=int(batch_raw.get("alignment_batch_size", 16)),
            outcome_batch_size=int(batch_raw.get("outcome_batch_size", 8)),
            rewrite_batch_size=int(batch_raw.get("rewrite_batch_size", 8)),
            min_batch_size=int(batch_raw.get("min_batch_size", 1)),
            oom_backoff=bool(batch_raw.get("oom_backoff", True)),
        )
        result = cls(profile=profile, post_rewrite=post, judge_batching=batching)
        result._validate_basic()
        if str(env_type).lower() == "appworld" and profile:
            if profile != "structural_appworld":
                raise ValueError(
                    "supervision_generator.quality_profile must be "
                    "'structural_appworld' for AppWorld"
                )
            result._validate_appworld_profile(supervision_generation)
        return result

    def _validate_basic(self) -> None:
        if self.post_rewrite.min_meaningful_actions < 1:
            raise ValueError(
                "supervision_generator.post_rewrite_quality.min_meaningful_actions "
                "must be >= 1"
            )
        if self.post_rewrite.min_dependencies < 0:
            raise ValueError(
                "supervision_generator.post_rewrite_quality.min_dependencies must be >= 0"
            )
        if not 0 <= self.post_rewrite.contract_alignment_min_score <= 1:
            raise ValueError(
                "supervision_generator.post_rewrite_quality."
                "contract_alignment_min_score must be in [0, 1]"
            )
        for field_name in (
            "alignment_batch_size",
            "outcome_batch_size",
            "rewrite_batch_size",
            "min_batch_size",
        ):
            if getattr(self.judge_batching, field_name) < 1:
                raise ValueError(
                    f"supervision_generator.judge_batching.{field_name} must be >= 1"
                )

    def _validate_appworld_profile(
        self, supervision_generation: Mapping[str, Any]
    ) -> None:
        two_stage = _mapping(
            supervision_generation.get("two_stage_filter", {}),
            "supervision_generator.two_stage_filter",
        )
        canonical = _mapping(
            two_stage.get("canonical_query", {}),
            "supervision_generator.two_stage_filter.canonical_query",
        )
        composition = _mapping(
            supervision_generation.get("task_composition", {}),
            "supervision_generator.task_composition",
        )
        required_true = {
            "supervision_generator.two_stage_filter.enabled": two_stage.get("enabled"),
            "supervision_generator.two_stage_filter.canonical_query.enabled": canonical.get(
                "enabled"
            ),
            "supervision_generator.two_stage_filter.canonical_query."
            "fail_closed_on_leaky_rewrite": canonical.get(
                "fail_closed_on_leaky_rewrite"
            ),
            "supervision_generator.two_stage_filter.rewrite_reference_after_guided": (
                two_stage.get("rewrite_reference_after_guided")
            ),
            "supervision_generator.two_stage_filter.query_replay_alignment_enabled": (
                two_stage.get("query_replay_alignment_enabled")
            ),
            "supervision_generator.two_stage_filter.rewrite_query_alignment_enabled": (
                two_stage.get("rewrite_query_alignment_enabled")
            ),
            "supervision_generator.two_stage_filter.grounded_reference_fallback": (
                two_stage.get("grounded_reference_fallback")
            ),
            "supervision_generator.task_composition.enabled": composition.get("enabled"),
            "supervision_generator.task_composition."
            "require_cross_domain_dependency": composition.get(
                "require_cross_domain_dependency"
            ),
            "supervision_generator.post_rewrite_quality.enabled": (
                self.post_rewrite.enabled
            ),
            "supervision_generator.post_rewrite_quality."
            "require_connected_business_graph": (
                self.post_rewrite.require_connected_business_graph
            ),
            "supervision_generator.judge_batching.enabled": self.judge_batching.enabled,
        }
        for path, value in required_true.items():
            if value is not True:
                raise ValueError(f"{path} must be true")
        if canonical.get("rewrite_only_when_leaky") is not False:
            raise ValueError(
                "supervision_generator.two_stage_filter.canonical_query."
                "rewrite_only_when_leaky must be false for "
                "quality_profile=structural_appworld"
            )
        for key in (
            "reference_discovery_rollouts",
            "canonical_guided_rollouts",
            "free_rollouts",
        ):
            if int(two_stage.get(key, 0)) < 1:
                raise ValueError(
                    f"supervision_generator.two_stage_filter.{key} must be >= 1"
                )
        support = {
            str(item).strip().lower()
            for item in composition.get("support_domains", [])
        }
        if not {"supervisor", "api_docs"}.issubset(support):
            raise ValueError(
                "supervision_generator.task_composition.support_domains must include "
                "supervisor and api_docs"
            )


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return value
