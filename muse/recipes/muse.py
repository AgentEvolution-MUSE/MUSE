"""The reference MUSE policy, preserving stage ordering and checkpoint arbitration."""
from pathlib import Path
from muse.configuration import get_metacognitive_gating_config
from muse.paths import checkpoint_save_root
from muse.core.global_best_checkpoint import (
    ConvergenceTracker, EvaluationMetrics, GlobalBestCheckpoint, MetricDecision,
)


def should_request_supervision_refresh(decision, active_model_path):
    return bool(decision is MetricDecision.PROMOTE and active_model_path)


class MUSERecipe:
    """Default policy. Custom recipes implement evolve(engine) and may reuse services."""
    def evolve(self, engine):
        """
        Evolve the agent
        """
        engine.logger.info(f"Triggering Evolution Update...")
        evolve_iteration, degradation_time = 0, 0
        configured_max_attempts = engine.config.get("engine", {}).get(
            "max_evolution_attempts"
        )
        max_evolution_attempts = (
            None
            if configured_max_attempts is None
            else int(configured_max_attempts)
        )
        if max_evolution_attempts is not None and max_evolution_attempts <= 0:
            raise ValueError("engine.max_evolution_attempts must be positive")
        best_metrics = EvaluationMetrics(
            success_rate=0.0,
            mean_score=0.0,
            avg_success_steps=float("inf"),
            avg_steps=float("inf"),
        )
        save_root_dir = checkpoint_save_root(engine.config)
        checkpoint_root = (
            save_root_dir if save_root_dir.name == "muse_checkpoints" else save_root_dir / "muse_checkpoints"
        )
        run_save_dir = checkpoint_root / f"{engine.run_id}_MUSE"
        # This directory is reserved for the permanent global-best snapshot.
        # Per-attempt snapshots would turn rollback into "previous iteration"
        # rollback and can overwrite the actual best state.
        snapshot_root_dir = run_save_dir / "global_best_snapshot"
        snapshot_root_dir.mkdir(parents=True, exist_ok=True)
        best_evaluation_results = None
        engine._gating_deployed_results = None
        engine._gating_decision_context = {
            "decision": "baseline", "deployed_model_path": engine.config["agent"]["model_path"],
            "evidence_source": "current_evaluation",
        }
        if engine.config.get("engine", {}).get("eval_before_evolve", False):
            engine.logger.info(f"Running pre-evolution baseline evaluation before component exploration...")
            (
                baseline_results,
                baseline_metric,
                baseline_avg_steps,
                baseline_success_steps,
                baseline_mean_score,
            ) = engine.run_full_evaluation(
                evolved=True,
                stage_label=f"before_evolution_step_{engine.evolve_iteration + 1}",
            )
            engine.logger.info(
                f"Pre-evolution baseline success rate before step {engine.evolve_iteration + 1}: "
                f"{baseline_metric * 100:.2f}%"
                f"| Avg Steps: {baseline_avg_steps:.2f}"
                f"| Avg Success Steps: {baseline_success_steps:.2f}"
            )
            best_metrics = EvaluationMetrics(
                success_rate=baseline_metric,
                mean_score=baseline_mean_score,
                avg_success_steps=baseline_success_steps,
                avg_steps=baseline_avg_steps,
            )
            engine.metacognitive_gating_manager.update_evaluation(baseline_results)
            best_evaluation_results = baseline_results

        routing_plan = engine._diagnose_evolution_routing()

        gating_cfg = get_metacognitive_gating_config(engine.config)
        global_best = GlobalBestCheckpoint(
            best_metrics=best_metrics,
            degradation_threshold=gating_cfg.get(
                "degradation_threshold", -0.02
            ),
            agent_snapshot=engine.agent.create_snapshot(buffer_dir=snapshot_root_dir),
            trainer_snapshot=engine._trainer_snapshot(),
            model_path=engine.config['agent']['model_path'],
            best_evolve_iteration=engine.evolve_iteration,
        )
        convergence_tracker = ConvergenceTracker(
            sr_delta_threshold=gating_cfg.get(
                "delta_threshold", 0.02
            ),
            score_delta_threshold=gating_cfg.get(
                "score_delta_threshold", 0.005
            ),
            patience=gating_cfg.get(
                "convergence_patience", 3
            ),
        )
        engine._write_global_best_decision_record(
            {
                "current": dict(global_best.best_metrics._asdict()),
                "best_before": None,
                "decision": "baseline",
                "reason": "pre_evolution_full_evaluation",
                "materially_improved": False,
                "no_material_improvement_count": 0,
                "degradation_time": 0,
                "best_evolve_iteration": global_best.best_evolve_iteration,
            },
            evolve_iteration=engine.evolve_iteration,
        )
        if best_evaluation_results is not None:
            try:
                engine.tracker.log({
                    "Middle/Best_Test_SR": global_best.best_metric,
                    "Outer/Evolve_Iteration": engine.evolve_iteration,
                    "Outer/Deployment_Iteration": engine.iteration,
                })
            except Exception:
                engine.logger.warning("Unable to log baseline best Test SR.")

        while True:
            if not any(routing_plan.values()):
                unresolved = getattr(engine.metacognitive_gating_manager, "last_unresolved_routes", [])
                configured = engine.metacognitive_gating_manager._configured_routing() if unresolved else {}
                pending = [key for key in unresolved if configured.get(key, False)]
                if pending:
                    from muse.metacognitive_gating.structured_routing import MetacognitiveDiagnosisError
                    raise MetacognitiveDiagnosisError(
                        f"Evolution cannot proceed: diagnosis unresolved for {pending}. "
                        "This is not an all-disabled decision; evidence/window retained and no training forced."
                    )
                engine.logger.info(
                    "[MetacognitiveGating] All effective routes are disabled; "
                    "ending this evolution session without a redundant full "
                    "evaluation."
                )
                break

            candidate_model_path = None
            toolset_evolution_result = None
            component_rollouts = engine._component_rollout_requirements()

            # SG only inspects maintenance state when a routed capability can
            # consume the synthetic pool; expensive actions remain event-led.
            if engine._should_run_supervision(routing_plan):
                engine._supervision_active_consumers = []
                if routing_plan["evolve_model"]:
                    engine._supervision_active_consumers.append("trainer")
                if any(routing_plan[key] for key in ("evolve_experience", "evolve_principle", "evolve_toolset")):
                    engine._supervision_active_consumers.append("symbolic")
                engine._generate_supervision()

            if routing_plan["evolve_experience"]:
                engine._run_component_evolver(
                    engine.experience_evolver,
                    rollout_num=component_rollouts["experience"],
                )

            if routing_plan["evolve_principle"]:
                engine._run_component_evolver(
                    engine.principle_evolver,
                    rollout_num=component_rollouts["principle"],
                )

            if routing_plan["evolve_toolset"]:
                toolset_evolution_result = engine._run_component_evolver(
                    engine.toolset_evolver,
                    rollout_num=component_rollouts["toolset"],
                )

            if routing_plan["evolve_model"]:
                engine._prune_evolution_checkpoints(run_save_dir, global_best)
                candidate_model_path = engine._evolve_model_weights(
                    global_best.model_path
                )
                if candidate_model_path:
                    engine.config['agent']['model_path'] = candidate_model_path

                engine._prune_knowledge_base()

            only_toolset_routed = (
                routing_plan["evolve_toolset"]
                and not routing_plan["evolve_experience"]
                and not routing_plan["evolve_principle"]
                and not routing_plan["evolve_model"]
            )
            if (
                only_toolset_routed
                and isinstance(toolset_evolution_result, dict)
                and not toolset_evolution_result.get("changed", False)
            ):
                engine.evolve_iteration += 1
                engine.last_evolve_iteration = engine.iteration
                engine._probe_supervision_mastery()
                engine.logger.info(
                    f"[Toolset] Evolution produced no deployable state change (status={toolset_evolution_result.get('status', 'unchanged')}); skipping redundant full evaluation.",
                )
                break

            evolve_iteration += 1
            engine.logger.info(f"Evolution iteration {evolve_iteration} completed, evaluating evolved agent")
            engine.evolve_iteration += 1
            (
                current_results,
                current_metric,
                current_avg_steps,
                current_success_steps,
                current_mean_score,
            ) = engine.run_full_evaluation(evolved=True)
            current_metrics = EvaluationMetrics(
                success_rate=current_metric,
                mean_score=current_mean_score,
                avg_success_steps=current_success_steps,
                avg_steps=current_avg_steps,
            )

            engine.last_evolve_iteration = engine.iteration
            engine.logger.info(
                f"Evolve iteration {evolve_iteration} with SR "
                f"{current_metric * 100 :.2f}% | mean score "
                f"{current_mean_score:.4f} | avg steps "
                f"{current_avg_steps:.2f} | avg success steps "
                f"{current_success_steps:.2f}"
            )
            best_before = global_best.best_metrics
            decision = global_best.classify(current_metrics)
            candidate_decision = decision
            converged = False
            stop_after_mastery_probe = False
            model_state_restored = False
            deployed_results = current_results
            evidence_source = "current_evaluation"

            if decision is MetricDecision.RESTORE:
                engine.logger.warning(
                    f"Performance degraded ({current_metric * 100:.2f} < "
                    f"{global_best.best_metric * 100:.4f}). Restoring global-best..."
                )

                global_best.restore(
                    engine.agent,
                    engine.trainer,
                    engine.config,
                    model_runtime=engine.model_runtime,
                )
                deployed_results = best_evaluation_results
                evidence_source = "cached_global_best"
                degradation_time += 1
                decision_record = global_best.build_decision_record(
                    current_metrics,
                    decision,
                    materially_improved=False,
                    no_material_improvement_count=(
                        convergence_tracker.no_material_improvement_count
                    ),
                    degradation_time=degradation_time,
                )
                engine._write_global_best_decision_record(
                    decision_record,
                    evolve_iteration=engine.evolve_iteration,
                )

                if degradation_time >= gating_cfg.get("degradation_tolerance_time", 3):
                    engine.logger.info(f"Evolution stopped due to performance degradation.")
                    stop_after_mastery_probe = True
            else:
                engine.logger.info(
                    "Performance improved or remained within the exploration "
                    "band; applying global-best arbitration."
                )
                # An EXPLORE model rollback still needs a deployed-state check.
                # Do not reset consecutive degradations before that check.
                converged = convergence_tracker.observe(
                    current_metrics,
                    best_before,
                )
                materially_improved = (
                    convergence_tracker.is_material_improvement(
                        current_metrics,
                        best_before,
                    )
                )
                decision_record = global_best.build_decision_record(
                    current_metrics,
                    decision,
                    materially_improved=materially_improved,
                    no_material_improvement_count=(
                        convergence_tracker.no_material_improvement_count
                    ),
                    degradation_time=degradation_time,
                )
                engine._write_global_best_decision_record(
                    decision_record,
                    evolve_iteration=engine.evolve_iteration,
                )

                if decision is MetricDecision.PROMOTE:
                    best_evaluation_results = current_results
                    global_best.promote(
                        current_metrics,
                        engine.agent.create_snapshot(buffer_dir=snapshot_root_dir),
                        engine._trainer_snapshot(),
                        engine.config['agent']['model_path'],
                        evolve_iteration=engine.evolve_iteration,
                    )
                    if (
                        engine.supervision_generation_manager is not None
                        and not converged
                        and should_request_supervision_refresh(
                            decision,
                            engine.config["agent"]["model_path"],
                        )
                    ):
                        engine.supervision_generation_manager.request_refresh(
                            model_path=engine.config["agent"]["model_path"],
                            evolve_iteration=engine.evolve_iteration,
                            test_metric=current_metric,
                        )
                    engine.logger.success(
                        f"👑 [Global Best] Promoted permanent snapshot at "
                        f"metric {current_metric * 100:.2f}%"
                    )

                model_state_restored = engine._restore_exploration_model_state(
                    global_best=global_best,
                    candidate_model_path=candidate_model_path,
                    decision=decision,
                    converged=converged,
                )
                if model_state_restored:
                    engine.logger.info(
                        "[Global Best] EXPLORE candidate archived; restored "
                        "Actor/Ref to the global-best model while retaining "
                        "the current Symbolic knowledge state."
                    )

                # The Evolution attempt was already counted immediately before
                # evaluation. Do not increment again on acceptance: one outer
                # Evolution iteration must correspond to exactly one version.
                engine.last_evolve_iteration = engine.iteration

                # Convergence Check
                if converged:
                    engine.logger.info(
                        f'Evolution converged after {convergence_tracker.no_material_improvement_count} consecutive evaluations without material improvement. Restoring global-best iteration {global_best.best_evolve_iteration}.',
                    )
                    if decision is not MetricDecision.PROMOTE:
                        run_mode = str(
                            engine.config.get("engine", {}).get("run_mode", "evolution_once")
                        ).strip().lower()
                        has_mastery_probe = bool(
                            engine.supervision_generation_manager is not None
                            and engine.supervision_generation_manager.has_synthetic_tasks
                        )
                        if run_mode == "online" or has_mastery_probe:
                            global_best.restore(
                                engine.agent,
                                engine.trainer,
                                engine.config,
                                model_runtime=engine.model_runtime,
                            )
                        else:
                            global_best.restore_terminal_state(
                                agent=engine.agent,
                                config=engine.config,
                            )
                    stop_after_mastery_probe = True

            if not stop_after_mastery_probe and (
                model_state_restored or deployed_results is None
            ):
                # A model-only rollback retains newer Symbolic assets. Neither
                # candidate nor old-best rollouts describe this hybrid state.
                (
                    deployed_results, deployed_sr, deployed_avg_steps,
                    deployed_success_steps, deployed_mean_score,
                ) = engine.run_full_evaluation(
                    evolved=True, stage_label="deployed_after_restore"
                )
                evidence_source = "fresh_deployed_after_restore"
                deployed_metrics = EvaluationMetrics(
                    success_rate=deployed_sr,
                    mean_score=deployed_mean_score,
                    avg_success_steps=deployed_success_steps,
                    avg_steps=deployed_avg_steps,
                )
                deployed_decision = global_best.classify(deployed_metrics)
                decision_record["post_restore"] = {
                    "current": dict(deployed_metrics._asdict()),
                    "decision": deployed_decision.value,
                    "action": "retain_current_symbolic",
                }
                if deployed_decision is MetricDecision.RESTORE:
                    engine.logger.warning(
                        f"[Global Best] Restored hybrid degraded to {deployed_sr:.2%} "
                        f"vs best {global_best.best_metric:.2%}; restoring complete "
                        "global-best model and Symbolic state."
                    )
                    global_best.restore(
                        engine.agent, engine.trainer, engine.config,
                        model_runtime=engine.model_runtime,
                    )
                    decision = MetricDecision.RESTORE
                    degradation_time += 1
                    deployed_results = best_evaluation_results
                    evidence_source = "cached_global_best"
                    decision_record["post_restore"]["action"] = "restore_complete_global_best"
                    if degradation_time >= gating_cfg.get(
                        "degradation_tolerance_time", 3
                    ):
                        engine.logger.info("Evolution stopped due to deployed-state degradation.")
                        stop_after_mastery_probe = True
                elif deployed_decision is MetricDecision.PROMOTE:
                    promoted = global_best.promote(
                        deployed_metrics,
                        engine.agent.create_snapshot(buffer_dir=snapshot_root_dir),
                        engine._trainer_snapshot(),
                        engine.config["agent"]["model_path"],
                        evolve_iteration=engine.evolve_iteration,
                    )
                    if promoted:
                        best_evaluation_results = deployed_results
                        decision = MetricDecision.PROMOTE
                        if convergence_tracker.is_material_improvement(
                            deployed_metrics, best_before
                        ):
                            convergence_tracker.no_material_improvement_count = 0
                            decision_record["materially_improved"] = True
                            decision_record["no_material_improvement_count"] = 0
                        decision_record["best_evolve_iteration"] = (
                            global_best.best_evolve_iteration
                        )
                        decision_record["post_restore"]["action"] = (
                            "promote_restored_hybrid"
                        )
                        if (
                            engine.supervision_generation_manager is not None
                            and should_request_supervision_refresh(
                                deployed_decision,
                                engine.config["agent"]["model_path"],
                            )
                        ):
                            engine.supervision_generation_manager.request_refresh(
                                model_path=engine.config["agent"]["model_path"],
                                evolve_iteration=engine.evolve_iteration,
                                test_metric=deployed_sr,
                            )
                        engine.logger.success(
                            f"👑 [Global Best] Promoted restored hybrid snapshot at "
                            f"metric {deployed_sr * 100:.2f}%"
                        )

            if decision is not MetricDecision.RESTORE:
                degradation_time = 0
            decision_record["degradation_time"] = degradation_time
            decision_record["final_deployment"] = {
                "model_path": engine.config["agent"]["model_path"],
                "symbolic_state": "global_best" if decision is MetricDecision.RESTORE or converged else "current",
                "evidence_source": "cached_global_best" if converged else evidence_source,
            }
            engine._write_global_best_decision_record(
                decision_record, evolve_iteration=engine.evolve_iteration,
            )
            try:
                # Historical best is not a new measurement of restored state.
                engine.tracker.log({
                    "Middle/Best_Test_SR": global_best.best_metric,
                    "Outer/Evolve_Iteration": engine.evolve_iteration,
                    "Outer/Deployment_Iteration": engine.iteration,
                })
            except Exception:
                engine.logger.warning("Unable to log best Test SR.")

            engine._probe_supervision_mastery()
            engine._prune_evolution_checkpoints(run_save_dir, global_best)
            if stop_after_mastery_probe:
                break
            if (
                max_evolution_attempts is not None
                and evolve_iteration >= max_evolution_attempts
            ):
                engine.logger.info(
                    f'Evolution stopped after configured max_evolution_attempts={max_evolution_attempts}.',
                )
                break

            engine._gating_deployed_results = deployed_results
            engine._gating_decision_context = {
                "decision": decision.value,
                "candidate_decision": candidate_decision.value,
                "candidate_iteration": engine.evolve_iteration,
                "candidate_metrics": dict(current_metrics._asdict()),
                "deployed_model_path": engine.config["agent"]["model_path"],
                "best_evolve_iteration": global_best.best_evolve_iteration,
                "symbolic_state": "global_best" if decision is MetricDecision.RESTORE else "current",
                "evidence_source": evidence_source,
                "candidate_evidence_is_deployed": evidence_source == "current_evaluation",
            }
            engine._gating_component_feedback = (getattr(engine, "_gating_component_feedback", []) + [{
                "module": "model" if routing_plan["evolve_model"] else "joint_symbolic",
                "evolve_iteration": engine.evolve_iteration,
                "decision": candidate_decision.value,
                "candidate_metrics": dict(current_metrics._asdict()),
                "comparison_best_metrics": dict(best_before._asdict()),
                "interpretation": "Joint candidate outcome; not isolated causal effect of a module.",
            }])[-12:]
            routing_plan = engine._reroute_after_evaluation(current_results)

        engine.metacognitive_gating_manager.reset_window()

