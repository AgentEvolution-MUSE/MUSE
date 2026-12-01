from __future__ import annotations

import random
import uuid
from collections import defaultdict

from .base import ComponentEvolver, EvolutionRunContext, str_to_data_id
from typing import Dict, Any, Sequence, Union


def _is_explicit_synthetic_task(task_obj) -> bool:
    """Restrict admission only when canonical provenance proves synthesis."""
    task_id = str(getattr(task_obj, "task_id", "") or "").strip()
    source_task_id = str(
        (getattr(task_obj, "metadata", None) or {}).get("source_task_id")
        or ""
    ).strip()
    return bool(source_task_id and source_task_id != task_id)


def _synthetic_tool_admission(
    task_obj,
    base_decision: str,
    control_scores,
    test_scores,
    *,
    synthetic_success_threshold: float = 0.6,
):
    """Require non-regressing outcome evidence before a synthetic Tool activates."""
    if not _is_explicit_synthetic_task(task_obj):
        return True, "original_policy", 0, 0

    from muse.experience.experience_policy import (
        evaluate_synthetic_experience_admission,
    )

    admission = evaluate_synthetic_experience_admission(
        base_decision,
        control_scores,
        test_scores,
        synthetic_success_threshold=synthetic_success_threshold,
        strict_completion_threshold=1.0,
    )
    return (
        admission.accepted,
        admission.reason,
        admission.metrics["control_strict_completion_count"],
        admission.metrics["test_strict_completion_count"],
    )


class ToolsetEvolver(ComponentEvolver):
    """Generate, verify, and manage Functional Toolset candidates."""

    def _deployable_tool_snapshot(self):
        """Snapshot the currently deployable tools for the active environment."""
        manager = getattr(self.agent, "functional_toolset_manager", None)
        getter = getattr(manager, "_retrieval_tools_items_current_env", None)
        if not callable(getter):
            return None
        items, mode = getter()
        return (
            str(mode),
            tuple(
                sorted(
                    (
                        str(name),
                        str(getattr(tool, "lifecycle", "shadow")),
                        str(getattr(tool, "code", "")),
                    )
                    for name, tool in items
                )
            ),
        )

    async def evolve(self, rollout_results, context: EvolutionRunContext):
        """
        [Toolset Evolution with Strict A/B Verification]
        1) Propose: propose candidate tools from training trajectories without committing them.
        2) Verify: validate each candidate with Control/Test A/B evaluation.
        3) Commit: store only accepted candidates and assign initial utility scores.
        """
        from muse.symbolic_integration.observability import summarize_symbolic_delivery
        from muse.experience.experience_policy import evaluate_experience_candidate
        from muse.utils.debug_artifacts import (
            write_symbolic_delivery_artifacts,
            write_tool_evolution_artifact,
        )

        try:
            task_pool = list(context.task_pool)
            toolset_config = self.component_config(
                "functional_toolset", "toolset"
            )
            before_deployable = self._deployable_tool_snapshot()
            # =================================================================
            # Phase 1: propose candidates without immediately committing them.
            # =================================================================
            new_candidates = await self.agent.functional_toolset_manager.propose_new_tools(rollout_results)
            write_tool_evolution_artifact(
                self.run_dir,
                context.evolve_iteration,
                "proposal",
                proposal_report := getattr(
                    self.agent.functional_toolset_manager,
                    "last_proposal_report",
                    {"candidate_count": len(new_candidates)},
                ),
                artifact_writer=self.artifact_writer,
            )
            write_tool_evolution_artifact(
                self.run_dir,
                context.evolve_iteration,
                "synthesis",
                {
                    "pattern_count": proposal_report.get("pattern_count", 0),
                    "records": proposal_report.get("synthesis_records", []),
                },
                artifact_writer=self.artifact_writer,
            )
            write_tool_evolution_artifact(
                self.run_dir,
                context.evolve_iteration,
                "rejections",
                {
                    "statistics": proposal_report.get("statistics", {}),
                    "samples": proposal_report.get("rejection_samples", {}),
                },
                artifact_writer=self.artifact_writer,
            )
            shadow_candidates = self.agent.functional_toolset_manager.get_shadow_validation_candidates()
            if not new_candidates and not shadow_candidates:
                self.logger.info(f"[Toolset] No new or shadow Tool candidates to verify this round.")
                return {
                    "status": "no_candidate",
                    "changed": False,
                    "candidate_count": 0,
                }

            self.logger.info(
                f"[Toolset] Proposed {len(new_candidates)} new candidate(s) and "
                f"scheduled {len(shadow_candidates)} shadow candidate(s)."
            )
            candidates_to_verify = self.agent.functional_toolset_manager.dedup_candidates(new_candidates)
            registered_names = []
            for candidate in candidates_to_verify:
                candidate["tool_obj"].created_at_evolve_iteration = int(
                    context.evolve_iteration
                )
                if self.agent.functional_toolset_manager.register_candidate(candidate):
                    registered_names.append(candidate["tool_name"])
            if registered_names:
                self.agent.functional_toolset_manager.save_toolset(
                    self.run_dir / 'tools' / 'toolset.json'
                )
            candidates_to_verify.extend(shadow_candidates)
            if not candidates_to_verify:
                self.logger.info(f"[Toolset] All candidates removed by dedup. Nothing to verify.")
                return {
                    "status": "deduplicated",
                    "changed": False,
                    "candidate_count": 0,
                }

            self.logger.info(
                f"🧪 [Toolset Verification] Testing {len(candidates_to_verify)} tool candidate(s)..."
            )

            # =================================================================
            # 🧪 Phase 2: Strict A/B Verification
            # =================================================================
            verify_repeats = toolset_config.get("verify_repeats", 4)
            verify_task_num = toolset_config.get("verify_task_num", 4)
            verify_task_infos = []
            mixed_tasks = task_pool
            task_map = {t.task_id: t for t in mixed_tasks}

            # Tools derive from task-specific API patterns, so sampling unrelated tasks
            # only adds noise. Build a task-to-API index to identify other tasks sharing
            # the same APIs as the candidate tool, and cross-validate only on these related tasks.
            task_api_index: Dict[str, set] = {}
            for _tid, _results in (rollout_results or {}).items():
                apis = set()
                for traj in _results:
                    analysis = self.agent.functional_toolset_manager.analyze_trajectory(
                        traj
                    )
                    apis.update(analysis.api_set)
                if apis:
                    task_api_index[_tid] = apis

            for cand in candidates_to_verify:
                tid = cand["source_task_id"]
                candidate_tool = (cand["tool_name"], cand["tool_obj"])

                source_task = task_map.get(tid)
                cand_apis = set(
                    self.agent.functional_toolset_manager.analyzer.extract_api_calls(
                        cand["tool_obj"].code
                    )
                )
                min_api_overlap = toolset_config.get("verify_api_min_overlap", 2)
                min_api_jaccard = toolset_config.get(
                    "verify_api_jaccard_threshold", 0.3
                )

                # Related tasks: intersection size >= 2 or Jaccard >= threshold, avoiding false relevance from one generic shared API.
                related_tasks = []
                if cand_apis:
                    for other_tid, other_apis in task_api_index.items():
                        if other_tid == tid:
                            continue
                        overlap = cand_apis & other_apis
                        if not overlap:
                            continue
                        union = cand_apis | other_apis
                        jaccard = len(overlap) / len(union) if union else 0.0
                        if len(overlap) >= min_api_overlap or jaccard >= min_api_jaccard:
                            other_task = task_map.get(other_tid)
                            if other_task:
                                related_tasks.append(other_task)

                extra_count = min(verify_task_num - 1, len(related_tasks))
                extra_tasks = random.sample(related_tasks, extra_count) if extra_count > 0 else []
                verify_tasks = ([source_task] if source_task else []) + extra_tasks

                self.logger.info(
                    f"[Tool Verify] {cand['tool_name']}: source={tid[:8]}, "
                    f"apis={cand_apis}, related_tasks={len(related_tasks)}, "
                    f"sampled_extra={len(extra_tasks)}, total_verify={len(verify_tasks)}"
                )

                for task_obj in verify_tasks:
                    v_tid = task_obj.task_id
                    task_obj = self.with_rollout_query(
                        task_obj, (rollout_results or {}).get(v_tid, ())
                    )
                    env_task_id = (task_obj.metadata or {}).get("source_task_id", v_tid)
                    data_id_str = str_to_data_id(v_tid)
                    control_assets, test_assets = self.materialize_static_ab_assets(
                        task_obj,
                        "tool",
                        candidate_tool,
                    )
                    control_revision = self.static_asset_revision(
                        task_obj, control_assets
                    )
                    test_revision = self.static_asset_revision(
                        task_obj, test_assets
                    )

                    for rep in range(verify_repeats):
                        uid_suffix = uuid.uuid4().hex[:6]
                        ctrl_uid = f"tool_verify_{cand['tool_id'][:6]}_{v_tid}_CTRL_{rep}_{uid_suffix}"
                        test_uid = f"tool_verify_{cand['tool_id'][:6]}_{v_tid}_TEST_{rep}_{uid_suffix}"
                        verify_task_infos.append({
                            "task_id": v_tid,
                            "rollout_uid": ctrl_uid,
                            "rollout_id": str(rep),
                            "task_obj": task_obj,
                            "env_task_id": env_task_id,
                            "data_id": data_id_str,
                            "context_mode": "static",
                            "static_assets": control_assets,
                            "asset_revision": control_revision,
                            "is_control": True,
                            "candidate_ref": cand,
                        })
                        verify_task_infos.append({
                            "task_id": v_tid,
                            "rollout_uid": test_uid,
                            "rollout_id": str(rep),
                            "task_obj": task_obj,
                            "env_task_id": env_task_id,
                            "data_id": data_id_str,
                            "context_mode": "static",
                            "static_assets": test_assets,
                            "asset_revision": test_revision,
                            "is_control": False,
                            "candidate_ref": cand,
                        })
            verify_temperature = toolset_config.get("verify_temperature", 0.3)
            verify_task_infos = self.share_verification_controls(
                verify_task_infos,
                module_type="tool",
                temperature=verify_temperature,
                model_revision=str(context.evolve_iteration),
            )
            verify_results = await self.rollout_service.evaluate_tasks(task_infos=verify_task_infos, task_pool=mixed_tasks, temperature=verify_temperature)
            symbolic_summary = summarize_symbolic_delivery(verify_results)
            write_symbolic_delivery_artifacts(
                self.run_dir,
                "static_ab",
                f"iteration_{context.evolve_iteration}.jsonl",
                verify_results,
                summary=symbolic_summary,
                artifact_writer=self.artifact_writer,
            )
            self.logger.info(
                f'[Symbolic delivery summary][static_ab] {symbolic_summary}',
            )

            # =================================================================
            # Phase 3: Compare & Commit (scores + step counts).
            # =================================================================
            ctrl_scores = defaultdict(list)
            test_scores = defaultdict(list)
            ctrl_steps = defaultdict(list)
            test_steps = defaultdict(list)
            test_called_tasks = defaultdict(set)
            test_call_count = defaultdict(int)
            test_call_success_count = defaultdict(int)
            test_call_failure_count = defaultdict(int)
            info_by_uid = {info["rollout_uid"]: info for info in verify_task_infos}

            for res in verify_results:
                info = info_by_uid.get(res.get("rollout_uid"))
                if not info:
                    self.logger.warning(
                        f"⚠️ UID {res.get('rollout_uid')} not found in tool verification tasks. Skipping."
                    )
                    continue
                traj = res.get("trajectory", [])
                step_count = sum(
                    1 for msg in traj if isinstance(msg, dict) and msg.get("role") == "assistant"
                )
                for candidate_ref in info["candidate_refs"]:
                    tool_id = candidate_ref["tool_id"]
                    if info["is_control"]:
                        ctrl_scores[tool_id].append(res.get("score", 0.0))
                        ctrl_steps[tool_id].append(step_count)
                    else:
                        test_scores[tool_id].append(res.get("score", 0.0))
                        test_steps[tool_id].append(step_count)
                        candidate_name = candidate_ref["tool_name"]
                        used_candidate = self.agent.functional_toolset_manager.get_used_tool_names_from_trajectory(
                            traj,
                            candidate_names={candidate_name},
                        )
                        if candidate_name in used_candidate:
                            execution_outcomes = (
                                self.agent.functional_toolset_manager
                                .get_tool_execution_outcomes_from_trajectory(
                                    traj,
                                    candidate_names={candidate_name},
                                )
                                .get(candidate_name, [])
                            )
                            test_call_count[tool_id] += max(
                                len(execution_outcomes), 1
                            )
                            test_called_tasks[tool_id].add(info["task_id"])
                            test_call_success_count[tool_id] += sum(
                                execution_outcomes
                            )
                            test_call_failure_count[tool_id] += sum(
                                not outcome for outcome in execution_outcomes
                            )

            accepted_count = 0
            accepted_tools = []
            ab_records = []
            cna_threshold = toolset_config.get("cna_threshold", 0.02)
            synthetic_success_threshold = float(
                self.config.get("supervision_generator", {})
                .get("soft_pool_lifecycle", {})
                .get("success_score_threshold", 0.6)
            )
            for cand in candidates_to_verify:
                tool_id = cand["tool_id"]
                tool_name = cand["tool_name"]
                c_scores = ctrl_scores[tool_id]
                t_scores = test_scores[tool_id]
                c_steps, t_steps = ctrl_steps[tool_id], test_steps[tool_id]

                # Require results on both A/B sides so one-sided failure with ctrl_avg=0 cannot spuriously trigger scenario C.
                if not c_scores or not t_scores:
                    self.agent.functional_toolset_manager.apply_static_ab_outcome(
                        cand,
                        outcome="neutral",
                    )
                    ab_records.append({
                        "tool_id": tool_id,
                        "tool_name": tool_name,
                        "outcome": "neutral_incomplete",
                        "control_runs": len(c_scores),
                        "test_runs": len(t_scores),
                        "call_count": test_call_count[tool_id],
                        "called_task_ids": sorted(test_called_tasks[tool_id]),
                        "lifecycle": cand["tool_obj"].lifecycle,
                        "lifecycle_reason": cand["tool_obj"].lifecycle_reason,
                    })
                    self.logger.warning(
                        f"❌ [Rejected - Incomplete] Tool {tool_name}: "
                        f"control_runs={len(c_scores)}, test_runs={len(t_scores)} "
                        f"(both arms required for A/B commit)."
                    )
                    continue

                ctrl_avg = sum(c_scores) / len(c_scores)
                test_avg = sum(t_scores) / len(t_scores)
                ctrl_avg_steps = sum(c_steps) / len(c_steps) if c_steps else 0.0
                test_avg_steps = sum(t_steps) / len(t_steps) if t_steps else 0.0
                tool_obj = cand["tool_obj"]
                paired_runs = min(len(c_scores), len(t_scores))
                tool_obj.static_ab_count = int(getattr(tool_obj, "static_ab_count", 0)) + paired_runs
                tool_obj.static_ab_gain_sum = float(getattr(tool_obj, "static_ab_gain_sum", 0.0)) + (test_avg - ctrl_avg) * paired_runs
                tool_obj.shadow_exposure_count = int(getattr(tool_obj, "shadow_exposure_count", 0)) + len(t_scores)
                tool_obj.call_count = int(getattr(tool_obj, "call_count", 0)) + test_call_count[tool_id]
                tool_obj.execution_success_count = int(getattr(tool_obj, "execution_success_count", 0)) + test_call_success_count[tool_id]
                tool_obj.execution_failure_count = int(getattr(tool_obj, "execution_failure_count", 0)) + test_call_failure_count[tool_id]
                tool_obj.validation_task_ids = sorted(
                    set(getattr(tool_obj, "validation_task_ids", []) or [])
                    | set(test_called_tasks[tool_id])
                )
                tool_obj.validation_level = "end_to_end_score"

                base_decision, _ = evaluate_experience_candidate(
                    ctrl_avg,
                    test_avg,
                    ctrl_avg_steps,
                    test_avg_steps,
                    cna_threshold,
                    cna_threshold,
                )
                source_task = task_map.get(str(cand.get("source_task_id") or ""))
                (
                    synthetic_accepted,
                    synthetic_reason,
                    control_strict_count,
                    test_strict_count,
                ) = _synthetic_tool_admission(
                    source_task,
                    base_decision,
                    c_scores,
                    t_scores,
                    synthetic_success_threshold=synthetic_success_threshold,
                )
                is_synthetic = _is_explicit_synthetic_task(source_task)

                # Synthetic assets use outcome-boundary admission before the
                # original Tool policy evaluates efficiency or mean CNA.
                if (
                    is_synthetic
                    and synthetic_accepted
                ):
                    init_cna = min(
                        1.0,
                        max(
                            0.0,
                            (test_avg - ctrl_avg)
                            / max(1e-12, 1.0 - ctrl_avg),
                        ),
                    )
                    self.agent.functional_toolset_manager.commit_tool(
                        cand,
                        initial_score=init_cna,
                    )
                    accepted_count += 1
                    accepted_tools.append(tool_name)
                    self.logger.info(
                        "✅ [Accepted - Synthetic Outcome] Tool "
                        f"{tool_name}: {synthetic_reason} | "
                        f"Control {ctrl_avg:.2f} -> Test {test_avg:.2f}, "
                        f"Strict {control_strict_count} -> "
                        f"{test_strict_count} | Init Utility: "
                        f"{init_cna:.2f}"
                    )
                elif (
                    is_synthetic
                    and base_decision in {
                        "high_efficiency",
                        "efficiency_tiebreak",
                        "score_gain",
                    }
                    and not synthetic_accepted
                ):
                    self.agent.functional_toolset_manager.apply_static_ab_outcome(
                        cand,
                        outcome="neutral",
                        initial_score=0.0,
                    )
                    self.logger.warning(
                        "🌘 [Shadow - Synthetic Outcome Gate] Tool "
                        f"{tool_name}: {synthetic_reason} | "
                        f"Control {ctrl_avg:.2f} -> Test {test_avg:.2f}, "
                        f"Strict {control_strict_count} -> "
                        f"{test_strict_count}"
                    )
                elif ctrl_avg >= 0.99 and test_avg >= 0.99:
                    if test_avg_steps < ctrl_avg_steps * 0.8:
                        init_cna = 0.5
                        self.agent.functional_toolset_manager.commit_tool(cand, initial_score=init_cna)
                        accepted_count += 1
                        accepted_tools.append(tool_name)
                        self.logger.info(
                            f"⚡ [Accepted - High Efficiency] Tool {tool_name}: "
                            f"Score 1.0, Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} | Init Utility: {init_cna:.2f}"
                        )
                    else:
                        init_cna = 0.0
                        self.agent.functional_toolset_manager.apply_static_ab_outcome(
                            cand,
                            outcome="neutral",
                            initial_score=init_cna,
                        )
                        self.logger.info(
                            f"🛡️ [Shadow - Neutral] Tool {tool_name}: "
                            f"Both scored ~1.0, Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} | Init Utility: {init_cna:.2f}"
                        )
                # Scenario B: tied scores require a step reduction >15% before committing.
                elif abs(test_avg - ctrl_avg) <= cna_threshold and max(ctrl_avg, test_avg) > 0:
                    if test_avg_steps < ctrl_avg_steps * 0.85:
                        init_cna = 0.2
                        self.agent.functional_toolset_manager.commit_tool(cand, initial_score=init_cna)
                        accepted_count += 1
                        accepted_tools.append(tool_name)
                        self.logger.info(
                            f"⚖️ [Accepted - Tiebreaker Win] Tool {tool_name}: "
                            f"Score {ctrl_avg:.2f} ≈ {test_avg:.2f}, Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} | Init Utility: {init_cna:.2f}"
                        )
                    else:
                        self.agent.functional_toolset_manager.apply_static_ab_outcome(
                            cand,
                            outcome="neutral",
                            initial_score=0.0,
                        )
                        self.logger.warning(
                            f"🌘 [Shadow - Tie] Tool {tool_name}: "
                            f"Score {ctrl_avg:.2f} ≈ {test_avg:.2f}, Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} (No efficiency gain)"
                        )
                # Scenario C: substantial score improvement.
                elif test_avg > ctrl_avg + cna_threshold:
                    if ctrl_avg >= 1.0 - 1e-5:
                        init_cna = 1.0
                    else:
                        init_cna = (test_avg - ctrl_avg) / (1.0 - ctrl_avg)
                    self.agent.functional_toolset_manager.commit_tool(cand, initial_score=init_cna)
                    accepted_count += 1
                    accepted_tools.append(tool_name)
                    self.logger.info(
                        f"✅ [Accepted] Tool {tool_name}: "
                        f"Control {ctrl_avg:.2f} -> Test {test_avg:.2f}, "
                        f"Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} | Init Utility: {init_cna:.2f}"
                    )
                # Scenario D: no marginal benefit or degraded performance.
                else:
                    self.agent.functional_toolset_manager.apply_static_ab_outcome(
                        cand,
                        outcome="negative",
                        initial_score=test_avg - ctrl_avg,
                    )
                    self.logger.warning(
                        f"⛔ [Disabled - Negative] Tool {tool_name}: "
                        f"Control {ctrl_avg:.2f} -> Test {test_avg:.2f}, "
                        f"Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} (No marginal improvement)"
                    )

                ab_records.append({
                    "tool_id": tool_id,
                    "tool_name": tool_name,
                    "control_average": ctrl_avg,
                    "test_average": test_avg,
                    "score_delta": test_avg - ctrl_avg,
                    "control_average_steps": ctrl_avg_steps,
                    "test_average_steps": test_avg_steps,
                    "call_count": test_call_count[tool_id],
                    "call_success_count": test_call_success_count[tool_id],
                    "call_failure_count": test_call_failure_count[tool_id],
                    "called_task_ids": sorted(test_called_tasks[tool_id]),
                    "synthetic_task": is_synthetic,
                    "base_decision": base_decision,
                    "synthetic_admission_decision": (
                        "accepted" if synthetic_accepted else "shadow"
                    ) if is_synthetic else None,
                    "synthetic_admission_reason": (
                        synthetic_reason if is_synthetic else None
                    ),
                    "control_strict_completion_count": control_strict_count,
                    "test_strict_completion_count": test_strict_count,
                    "lifecycle": tool_obj.lifecycle,
                    "lifecycle_reason": tool_obj.lifecycle_reason,
                })

            total_candidates = len(candidates_to_verify)
            rejected_count = total_candidates - accepted_count
            self.logger.info(
                f"[Toolset] Verification finished: accepted={accepted_count}/{total_candidates}, "
                f"rejected={rejected_count}."
            )
            self.logger.info(
                f"[Toolset] Commit summary: this round committed {accepted_count} tool(s); "
                f"current tool bank size={len(self.agent.functional_toolset_manager.tools)}; "
                f"accepted_tools={accepted_tools[:20]}"
            )
            write_tool_evolution_artifact(
                self.run_dir,
                context.evolve_iteration,
                "static_ab",
                {
                    "candidate_count": total_candidates,
                    "positive_count": accepted_count,
                    "records": ab_records,
                },
                artifact_writer=self.artifact_writer,
            )

            # Optional reflection still reuses one training-task validation, but this path is outside deployment
            # testing and does not update Tool runtime counters or online utility.
            target_task_ids = list(rollout_results.keys())
            verify_results = await self.rollout_service.evaluate_tasks(task_ids=target_task_ids, task_pool=mixed_tasks)

            self.agent.functional_toolset_manager.prune_tools()
            # Save the toolset.
            self.agent.functional_toolset_manager.save_toolset(self.run_dir / 'tools' / 'toolset.json')

            if self.config.get("engine", {}).get("alma_toolset_reflect", True):
                from muse.functional_toolset.alma_toolset import reflect_and_update_toolset_design
                await reflect_and_update_toolset_design(
                    self.agent,
                    verify_results,
                    self.run_dir,
                    self.config,
                    context.deployment_iteration,
                    evaluate_fn=self.rollout_service.evaluate_tasks,
                )
            after_deployable = self._deployable_tool_snapshot()
            deployable_changed = (
                before_deployable is not None
                and after_deployable is not None
                and after_deployable != before_deployable
            )
            changed = bool(accepted_count) or deployable_changed
            return {
                "status": "updated" if changed else "verified_no_gain",
                "changed": changed,
                "deployable_changed": deployable_changed,
                "candidate_count": total_candidates,
                "accepted_count": accepted_count,
            }
        except Exception as e:
            try:
                write_tool_evolution_artifact(
                    self.run_dir,
                    context.evolve_iteration,
                    "failure",
                    {
                        "stage": "toolset_evolution",
                        "error_type": type(e).__name__,
                        "error": str(e),
                    },
                    artifact_writer=self.artifact_writer,
                )
            except Exception as artifact_error:
                self.logger.error(
                    f'Failed to persist Toolset evolution failure artifact: {artifact_error}',
                    exc_info=True,
                )
            self.logger.error(f"Error updating toolset: {e}", exc_info=True)
            raise
