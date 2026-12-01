from enum import Enum
from typing import NamedTuple, Optional, Union


class MetricDecision(Enum):
    EXPLORE = "explore"
    PROMOTE = "promote"
    RESTORE = "restore"


class EvaluationMetrics(NamedTuple):
    """Ordered full-evaluation signals used by checkpoint arbitration."""

    success_rate: float
    mean_score: float
    avg_success_steps: float
    avg_steps: float


def _coerce_metrics(
    value: Union[EvaluationMetrics, float, int],
) -> EvaluationMetrics:
    if isinstance(value, EvaluationMetrics):
        return value
    metric = float(value)
    return EvaluationMetrics(
        success_rate=metric,
        mean_score=metric,
        avg_success_steps=float("inf"),
        avg_steps=float("inf"),
    )


def compare_evaluation_metrics(
    current: EvaluationMetrics,
    best: EvaluationMetrics,
    *,
    epsilon: float = 1e-12,
) -> int:
    """Compare metrics lexicographically: SR, mean score, successful steps."""
    if current.success_rate > best.success_rate + epsilon:
        return 1
    if current.success_rate < best.success_rate - epsilon:
        return -1

    if current.mean_score > best.mean_score + epsilon:
        return 1
    if current.mean_score < best.mean_score - epsilon:
        return -1

    if current.avg_success_steps < best.avg_success_steps - epsilon:
        return 1
    if current.avg_success_steps > best.avg_success_steps + epsilon:
        return -1
    return 0


class ConvergenceTracker:
    """Track consecutive evaluations without a material improvement."""

    def __init__(
        self,
        *,
        sr_delta_threshold: float,
        score_delta_threshold: float,
        patience: int,
    ):
        self.sr_delta_threshold = max(0.0, float(sr_delta_threshold))
        self.score_delta_threshold = max(0.0, float(score_delta_threshold))
        self.patience = max(1, int(patience))
        self.no_material_improvement_count = 0

    def is_material_improvement(
        self,
        current: EvaluationMetrics,
        reference: EvaluationMetrics,
    ) -> bool:
        sr_delta = current.success_rate - reference.success_rate
        if sr_delta >= self.sr_delta_threshold:
            return True
        if abs(sr_delta) <= 1e-12:
            return (
                current.mean_score - reference.mean_score
                >= self.score_delta_threshold
            )
        return False

    def observe(
        self,
        current: EvaluationMetrics,
        reference: EvaluationMetrics,
    ) -> bool:
        if self.is_material_improvement(current, reference):
            self.no_material_improvement_count = 0
        else:
            self.no_material_improvement_count += 1
        return self.no_material_improvement_count >= self.patience


class GlobalBestCheckpoint:
    def __init__(
        self,
        best_metric: Optional[float] = None,
        degradation_threshold: float = 0.02,
        agent_snapshot=None,
        trainer_snapshot=None,
        model_path=None,
        *,
        best_metrics: Optional[EvaluationMetrics] = None,
        best_evolve_iteration: int = 0,
    ):
        if best_metrics is None:
            best_metrics = _coerce_metrics(best_metric or 0.0)
        self.best_metrics = _coerce_metrics(best_metrics)
        self.degradation_threshold = abs(float(degradation_threshold))
        self.agent_snapshot = agent_snapshot
        self.trainer_snapshot = self._anchor_trainer_snapshot(trainer_snapshot, model_path)
        self.model_path = model_path
        self.best_evolve_iteration = int(best_evolve_iteration)

    @property
    def best_metric(self) -> float:
        """Backward-compatible alias for the primary success-rate metric."""
        return self.best_metrics.success_rate

    def classify(
        self,
        current_metrics: Union[EvaluationMetrics, float],
    ) -> MetricDecision:
        current = _coerce_metrics(current_metrics)
        if compare_evaluation_metrics(current, self.best_metrics) > 0:
            return MetricDecision.PROMOTE
        if (
            current.success_rate
            >= self.best_metrics.success_rate - self.degradation_threshold
        ):
            return MetricDecision.EXPLORE
        return MetricDecision.RESTORE

    def promote(
        self,
        metrics: Union[EvaluationMetrics, float],
        agent_snapshot,
        trainer_snapshot,
        model_path,
        *,
        evolve_iteration: Optional[int] = None,
    ) -> bool:
        current = _coerce_metrics(metrics)
        if compare_evaluation_metrics(current, self.best_metrics) <= 0:
            return False
        self.best_metrics = current
        self.agent_snapshot = agent_snapshot
        self.trainer_snapshot = self._anchor_trainer_snapshot(trainer_snapshot, model_path)
        self.model_path = model_path
        if evolve_iteration is not None:
            self.best_evolve_iteration = int(evolve_iteration)
        return True

    @staticmethod
    def _anchor_trainer_snapshot(snapshot, model_path):
        if not snapshot or not model_path:
            return snapshot
        anchored = dict(snapshot)
        for key in ('actor_model_path', 'ref_model_path', 'tokenizer_path', 'processor_path'):
            if key in anchored and (key != 'processor_path' or anchored[key] is not None):
                anchored[key] = model_path
        return anchored

    def build_decision_record(
        self,
        current_metrics: Union[EvaluationMetrics, float],
        decision: MetricDecision,
        *,
        materially_improved: bool,
        no_material_improvement_count: int,
        degradation_time: int,
    ) -> dict:
        current = _coerce_metrics(current_metrics)
        best = self.best_metrics
        if decision is MetricDecision.RESTORE:
            reason = "success_rate_degradation"
        elif decision is MetricDecision.EXPLORE:
            reason = "within_exploration_band"
        elif current.success_rate > best.success_rate + 1e-12:
            reason = "higher_success_rate"
        elif current.mean_score > best.mean_score + 1e-12:
            reason = "equal_sr_higher_mean_score"
        else:
            reason = "equal_sr_score_fewer_success_steps"
        return {
            "current": dict(current._asdict()),
            "best_before": dict(best._asdict()),
            "decision": decision.value,
            "reason": reason,
            "materially_improved": bool(materially_improved),
            "no_material_improvement_count": int(
                no_material_improvement_count
            ),
            "degradation_time": int(degradation_time),
            "best_evolve_iteration": self.best_evolve_iteration,
        }

    def restore(self, agent, trainer, config, *, model_runtime=None) -> None:
        if model_runtime is None:
            agent.restore_from_snapshot(self.agent_snapshot)
            trainer.restore_from_snapshot(self.trainer_snapshot)
        else:
            model_runtime.restore_snapshots(
                agent_snapshot=self.agent_snapshot,
                trainer_snapshot=self.trainer_snapshot,
                model_path=self.model_path,
            )
        config["agent"]["model_path"] = self.model_path

    def restore_model_state(
        self,
        agent,
        trainer,
        config,
        *,
        model_runtime=None,
    ) -> None:
        """Restore only Actor/Ref state; retain evolved Symbolic knowledge."""
        if model_runtime is None:
            snapshot = dict(self.trainer_snapshot or {})
            snapshot.update({
                "actor_model_path": self.model_path,
                "ref_model_path": self.model_path,
                "tokenizer_path": self.model_path,
            })
            if snapshot.get("processor_path") is not None:
                snapshot["processor_path"] = self.model_path
            trainer.restore_from_snapshot(snapshot)
            agent.model_path = self.model_path
            agent.reload_agent(model_path=self.model_path)
        else:
            model_runtime.restore_model_state(
                trainer_snapshot=self.trainer_snapshot,
                model_path=self.model_path,
            )
        config["agent"]["model_path"] = self.model_path

    def restore_terminal_state(self, *, agent, config) -> None:
        """Restore selected state without rebuilding a runtime that will exit."""
        agent.restore_from_snapshot(
            self.agent_snapshot,
            reload_runtime=False,
        )
        agent.model_path = self.model_path
        config["agent"]["model_path"] = self.model_path
