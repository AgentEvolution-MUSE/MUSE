from __future__ import annotations

import copy
import hashlib
import json
import random
import uuid
from collections import defaultdict
from pathlib import Path

from .base import ComponentEvolver, EvolutionRunContext, str_to_data_id


class PrincipleEvolver(ComponentEvolver):
    """Promote, verify, and commit General Principle candidates."""

    def _verification_history(self, iteration):
        from muse.general_principles.verification_history import reconstruct_verification_history

        # A phase barrier makes history survive new Evolver instances and avoids
        # racing the background artifact writer. Read only this run's past.
        if self.artifact_writer is not None:
            self.artifact_writer.flush()
        artifacts = []
        directory = Path(self.run_dir) / "principles" / "evolution"
        for path in directory.glob("iteration_*_static_ab.json"):
            try:
                previous_iteration = int(path.name.split("_")[1])
                if previous_iteration >= iteration:
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
                    continue
                proposal_path = directory / f"iteration_{previous_iteration}_proposal.json"
                try:
                    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    proposal = {}
                payload["proposal_records"] = proposal.get("records", []) if isinstance(proposal, dict) else []
                payload["iteration"] = previous_iteration
                artifacts.append(payload)
            except (OSError, ValueError):
                # Partial or legacy artifacts cannot justify deferral.
                continue
        return reconstruct_verification_history(sorted(artifacts, key=lambda row: row["iteration"]))

    async def evolve(self, rollout_results, context: EvolutionRunContext):
        """
        [System Principle Evolution with Strict A/B Verification]
        1. Propose: distill candidates from existing high-scoring Experience.
        2. Isolate: isolate Principle in a controlled comparison, retaining dynamic Tools & Memories.
        3. Cross-Task A/B Test: cross-validate on multiple randomly sampled training tasks.
        4. Commit & Shadow: if the global mean win rate improves, assign CNA utility and commit, retaining and marking source Experience.
        """
        from muse.general_principles.principle_policy import (
            build_applicable_only_principle_ab_record,
            build_principle_judge_pool,
            build_global_principle_ab_record,
            prefilter_principle_judge_tasks,
            select_applicable_only_principle_verification_cohort,
            select_principle_verification_cohorts,
            select_principle_candidates,
            select_principle_verification_cohorts,
        )
        from muse.general_principles.config import (
            resolve_general_principle_config,
        )
        from muse.general_principles.principle_distillation import (
            build_training_usage_contexts_by_experience,
        )
        from muse.experience.experience_policy import (
            collect_dynamic_experience_ids_by_tid,
        )
        from muse.utils.debug_artifacts import write_principle_evolution_artifact
        from muse.general_principles.verification_history import (
            is_valid_verification_result,
            schedule_principle_verification,
        )

        task_pool = list(context.task_pool)
        principle_config = (
            resolve_general_principle_config(self.config)
            if "general_principles" in self.config
            else self.component_config("general_principles", "principle")
        )
        verification_mode = str(
            principle_config.get("verification_mode", "applicable_only")
        ).strip().lower()
        use_applicable_only = verification_mode == "applicable_only"
        distillation_mode = str(
            principle_config.get("distillation_mode", "structured")
        ).strip().lower()
        if distillation_mode != "structured":
            raise ValueError(
                "general_principles.distillation_mode must be 'structured'"
            )
        use_structured = True
        rollout_results = {} if rollout_results is None else rollout_results
        # Utility and frequency were already updated once at the end of this
        # training rollout. Prune before Principle promotion.
        if getattr(self.agent.experience_manager, "enabled", True):
            self.agent.experience_manager.prune_experiences()


        self.logger.info(f"Starting System Prompt Evolution Phase...")

        # =================================================================
        # 🧠 Phase 1: Propose Candidates
        # =================================================================
        emitted_experience_ids_by_tid = collect_dynamic_experience_ids_by_tid(
            rollout_results
        )
        distillation_training_tasks = [
            self.with_rollout_query(
                task_obj,
                rollout_results.get(task_obj.task_id, []),
            )
            for task_obj in task_pool
        ]
        training_usage_contexts_by_experience = (
            build_training_usage_contexts_by_experience(
                distillation_training_tasks,
                emitted_experience_ids_by_tid,
                max_contexts=int(
                    principle_config.get(
                        "max_distillation_training_contexts",
                        6,
                    )
                ),
            )
        )
        training_task_ids = {
            str(task_obj.task_id)
            for task_obj in task_pool
            if str(getattr(task_obj, "task_id", "") or "")
        }
        training_task_ids.update(
            str((getattr(task_obj, "metadata", None) or {}).get("source_task_id"))
            for task_obj in task_pool
            if (getattr(task_obj, "metadata", None) or {}).get(
                "source_task_id"
            )
        )
        proposed_candidates = (
            await self.agent.general_principle_manager.propose_new_principles(
                self.agent.experience_manager,
                training_usage_contexts_by_experience=(
                    training_usage_contexts_by_experience
                ),
                training_task_ids=training_task_ids,
            )
            or []
        )
        principle_iteration = int(context.evolve_iteration)
        parameter_context = {
            "model_revision": str(context.evolve_iteration),
            "deployment_iteration": int(context.deployment_iteration),
        }
        # Distillation uses bounded contexts; scheduling needs all observed
        # supporting tasks/families, independent of random verification cohorts.
        full_training_contexts = build_training_usage_contexts_by_experience(
            distillation_training_tasks,
            emitted_experience_ids_by_tid,
            max_contexts=len(distillation_training_tasks),
        )
        scheduled_candidates, verification_schedule = schedule_principle_verification(
            proposed_candidates,
            self._verification_history(principle_iteration),
            experiences=getattr(self.agent.experience_manager, "experiences", []),
            training_contexts_by_experience=full_training_contexts,
            parameter_context=parameter_context,
        )
        schedule_by_pid = {
            row["principle_id"]: row for row in verification_schedule["records"]
        }
        if use_structured:
            candidates_to_verify, candidate_verification_selection = (
                select_principle_candidates(
                    scheduled_candidates,
                    max_candidates=int(
                        principle_config.get(
                            "max_verification_candidates_per_iteration",
                            4,
                        )
                    ),
                )
            )
        else:
            candidates_to_verify = scheduled_candidates
            candidate_verification_selection = {
                "selection_mode": "all_proposed",
                "proposed_candidate_count": len(scheduled_candidates),
                "selected_candidate_count": len(candidates_to_verify),
                "deferred_candidate_count": 0,
                "selected_principle_ids": [
                    str(candidate.get("principle_id") or "")
                    for candidate in candidates_to_verify
                ],
                "deferred_principle_ids": [],
            }
        distillation_report = copy.deepcopy(
            getattr(
                self.agent.general_principle_manager,
                "last_distillation_report",
                {
                    "source_count": 0,
                    "proposed_count": 0,
                    "quality_rejected_count": 0,
                    "not_generalizable_count": 0,
                    "deduplicated_count": 0,
                    "training_source_rejected_count": 0,
                    "training_support_rejected_count": 0,
                    "records": [],
                },
            )
        )
        eligible_source_count = int(distillation_report.get("source_count", 0))
        execution_status = (
            "all_deferred" if proposed_candidates and not scheduled_candidates
            else "candidates_proposed" if proposed_candidates
            else "no_eligible_sources" if eligible_source_count == 0
            else "no_candidate_after_distillation"
        )
        # Reaching this stage means the route was activated. A missing source
        # is an execution outcome, not a negative metacognitive diagnosis.
        distillation_report.update(activated=True, execution_status=execution_status,
                                   verification_schedule=copy.deepcopy(verification_schedule))
        self.logger.info(
            f"[Principle] activated=True execution_status={execution_status} "
            f"eligible_sources={eligible_source_count} candidates={len(proposed_candidates)}"
        )
        write_principle_evolution_artifact(
            self.run_dir,
            principle_iteration,
            "distillation",
            distillation_report,
            artifact_writer=self.artifact_writer,
        )
        proposal_payload = {
            "iteration": principle_iteration,
            "activated": True,
            "execution_status": execution_status,
            "eligible_source_count": eligible_source_count,
            "quality_rejected_count": int(
                distillation_report.get("quality_rejected_count", 0)
            ),
            "not_generalizable_count": int(
                distillation_report.get("not_generalizable_count", 0)
            ),
            "deduplicated_count": int(
                distillation_report.get("deduplicated_count", 0)
            ),
            "training_source_rejected_count": int(
                distillation_report.get("training_source_rejected_count", 0)
            ),
            "training_support_rejected_count": int(
                distillation_report.get("training_support_rejected_count", 0)
            ),
            "distillation_mode": distillation_mode,
            "verification_mode": verification_mode,
            "verification_schedule": copy.deepcopy(verification_schedule),
            "parameter_context": parameter_context,
            "effective_principle_config": copy.deepcopy(principle_config),
            "candidate_count": len(proposed_candidates),
            "verification_candidate_count": len(candidates_to_verify),
            "candidate_verification_selection": copy.deepcopy(
                candidate_verification_selection
            ),
            "records": [
                {
                    "principle_id": candidate.get("principle_id"),
                    "text": candidate.get("text"),
                    "trigger": candidate.get("trigger", ""),
                    "action": candidate.get("action", ""),
                    "guard": candidate.get("guard", ""),
                    "retrieval_text": candidate.get("retrieval_text"),
                    "distillation_version": candidate.get(
                        "distillation_version"
                    ),
                    "source_experience_id": candidate.get("source_experience_id"),
                    "verification_history_snapshot": copy.deepcopy(
                        schedule_by_pid[candidate.get("principle_id")]["verification_history_snapshot"]
                    ),
                    "source_experience_score": candidate.get(
                        "source_experience_score"
                    ),
                    "source_experience_frequency": candidate.get(
                        "source_experience_frequency"
                    ),
                    "source_task_id": candidate.get("source_task_id"),
                    "training_support_task_ids": candidate.get(
                        "training_support_task_ids",
                        [],
                    ),
                    "training_support_family_count": candidate.get(
                        "training_support_family_count",
                        0,
                    ),
                }
                for candidate in proposed_candidates
            ],
        }
        write_principle_evolution_artifact(
            self.run_dir,
            principle_iteration,
            "proposal",
            proposal_payload,
            artifact_writer=self.artifact_writer,
        )

        if not candidates_to_verify:
            if not use_structured:
                self.logger.info(
                    "⚖️ [Principle] No valuable principle candidates proposed "
                    "this round."
                )
            else:
                self.logger.info(
                    "⚖️ [Principle] No Principle candidates selected for "
                    "verification this round."
                )
            write_principle_evolution_artifact(
                self.run_dir,
                principle_iteration,
                "static_ab",
                {
                    "iteration": principle_iteration,
                    "activated": True,
                    "execution_status": execution_status,
                    "verification_schedule": copy.deepcopy(verification_schedule),
                    "parameter_context": parameter_context,
                    "distillation_mode": distillation_mode,
                    "verification_mode": verification_mode,
                    "effective_principle_config": copy.deepcopy(
                        principle_config
                    ),
                    "proposed_candidate_count": len(proposed_candidates),
                    "candidate_count": 0,
                    "candidate_verification_selection": copy.deepcopy(
                        candidate_verification_selection
                    ),
                    "accepted_count": 0,
                    "cna_threshold": principle_config.get(
                        "cna_threshold",
                        0.05 if use_structured else 0.02,
                    ),
                    "min_positive_task_count": principle_config.get(
                        "min_positive_task_count", 2
                    ),
                    "records": [],
                },
                artifact_writer=self.artifact_writer,
            )
            return

        self.logger.info(
            f"🧪 [Principle Verification] Testing "
            f"{len(candidates_to_verify)} candidates | mode={verification_mode}"
        )

        # =================================================================
        # 🧪 Phase 2: Cross-Task A/B Testing (Strict Type Isolation)
        # =================================================================
        verify_task_infos = []

        # Principles are global, so evaluate generalization across multiple tasks.
        applicable_verify_task_num = int(
            principle_config.get(
                "applicable_verify_task_num",
                principle_config.get("verify_task_num", 8),
            )
        )
        verify_repeats = int(principle_config.get("verify_repeats", 6))
        min_positive_task_count = principle_config.get(
            "min_positive_task_count",
            2 if use_structured else 3,
        )
        min_applicable_task_count = int(
            principle_config.get(
                "min_applicable_task_count",
                2 if use_structured else 4,
            )
        )
        min_applicable_family_count = int(
            principle_config.get(
                "min_applicable_family_count",
                1 if use_structured else 2,
            )
        )
        if use_applicable_only:
            safety_verify_task_num = 0
            min_safety_task_count = 0
            safety_hard_negative_num = 0
        else:
            safety_verify_task_num = int(
                principle_config.get("safety_verify_task_num", 6)
            )
            min_safety_task_count = int(
                principle_config.get(
                    "min_safety_task_count",
                    4 if use_structured else 2,
                )
            )
            safety_hard_negative_num = int(
                principle_config.get("safety_hard_negative_num", 3)
            )
        rag_cfg = (
            self.agent.symbolic_integration_manager.get_rag_injection_config()
        )
        principle_min_relevance = rag_cfg["dynamic_allocation"]["thresholds"][
            "principle"
        ]
        verification_min_relevance = float(
            principle_config.get(
                "verification_prefilter_min_relevance",
                principle_config.get("verification_min_relevance", 0.38),
            )
        )
        if not 0.0 <= verification_min_relevance <= 1.0:
            raise ValueError(
                "general_principles.verification_prefilter_min_relevance must be "
                "between 0 and 1"
            )
        verification_prefilter_top_k = int(
            principle_config.get("verification_prefilter_top_k", 24)
        )

        hydrated_tasks = []
        query_available_task_count = 0
        for task_obj in task_pool:
            hydrated_task = self.with_rollout_query(
                task_obj,
                rollout_results.get(task_obj.task_id, []),
            )
            hydrated_tasks.append(hydrated_task)
            query_available_task_count += int(
                bool(str(getattr(hydrated_task, "query", "") or "").strip())
            )

        principle_task_selection = {}
        verify_temperature = principle_config.get("verify_temperature", 0.3)
        for cand in candidates_to_verify:
            pid = cand['principle_id']

            if use_structured:
                judge_tasks, judge_pool_report = build_principle_judge_pool(
                    cand,
                    hydrated_tasks,
                    self.agent.experience_manager.embed_model,
                )
            else:
                stable_seed = int(
                    hashlib.sha256(
                        f"{principle_iteration}:{pid}".encode("utf-8")
                    ).hexdigest()[:16],
                    16,
                )
                judge_tasks, prefilter_report = prefilter_principle_judge_tasks(
                    cand,
                    hydrated_tasks,
                    self.agent.experience_manager.embed_model,
                    min_relevance=verification_min_relevance,
                    related_top_k=verification_prefilter_top_k,
                    safety_candidate_count=max(
                        safety_verify_task_num * 2,
                        safety_verify_task_num,
                    ),
                    rng=random.Random(stable_seed),
                )
            judgments = (
                await self.agent.general_principle_manager.judge_principle_applicability(
                    cand,
                    judge_tasks,
                )
                if judge_tasks
                else {}
            )
            similarities_by_task = {}
            if use_structured:
                similarities_by_task = {
                    str(row.get("task_id") or ""): row.get("similarity")
                    for row in judge_pool_report.get("judge_tasks", [])
                }
            if use_applicable_only:
                applicable_tasks, cohort_report = (
                    select_applicable_only_principle_verification_cohort(
                        judge_tasks,
                        judgments,
                        similarities_by_task=similarities_by_task,
                        applicable_max_tasks=applicable_verify_task_num,
                        min_applicable_tasks=min_applicable_task_count,
                        min_applicable_families=min_applicable_family_count,
                        runtime_min_confidence=float(
                            principle_config.get(
                                "runtime_applicability_min_confidence",
                                0.7,
                            )
                        ),
                    )
                )
                safety_tasks = []
            elif use_structured:
                applicable_tasks, safety_tasks, cohort_report = (
                    select_principle_verification_cohorts(
                        judge_tasks,
                        judgments,
                        similarities_by_task=similarities_by_task,
                        applicable_max_tasks=applicable_verify_task_num,
                        safety_max_tasks=safety_verify_task_num,
                        safety_hard_negative_tasks=safety_hard_negative_num,
                        min_applicable_tasks=min_applicable_task_count,
                        min_applicable_families=min_applicable_family_count,
                        min_safety_tasks=min_safety_task_count,
                    )
                )
            else:
                applicable_tasks, safety_tasks, cohort_report = (
                    select_principle_verification_cohorts(
                        judge_tasks,
                        judgments,
                        applicable_max_tasks=applicable_verify_task_num,
                        safety_max_tasks=safety_verify_task_num,
                        min_applicable_tasks=min_applicable_task_count,
                        min_applicable_families=min_applicable_family_count,
                        min_safety_tasks=min_safety_task_count,
                        rng=random.Random(stable_seed + 1),
                    )
                )
            selection_report = {
                **cohort_report,
                "distillation_mode": distillation_mode,
                "verification_mode": verification_mode,
                "original_task_pool_count": len(task_pool),
                "query_available_task_count": query_available_task_count,
                "applicability_judgments": copy.deepcopy(judgments),
            }
            if use_structured:
                selection_report["exhaustive_judge_pool"] = judge_pool_report
            else:
                selection_report["verification_prefilter"] = prefilter_report
            principle_task_selection[pid] = selection_report
            if not selection_report["sufficient_coverage"]:
                coverage_label = (
                    "runtime-applicable"
                    if use_applicable_only
                    else ("dual-cohort" if not use_structured else "structured cohort")
                )
                coverage_counts = (
                    f"applicable={selection_report['applicable_task_count']} "
                    f"families={selection_report['applicable_family_count']}"
                )
                if not use_applicable_only:
                    coverage_counts += (
                        f" safety={selection_report['safety_task_count']}"
                    )
                self.logger.warning(
                    f"❌ [Principle Verification] {pid[:6]} lacks "
                    f"{coverage_label} coverage: "
                    f"{coverage_counts}."
                )
                continue

            cohort_tasks = [
                ("applicable", task_obj) for task_obj in applicable_tasks
            ] + [("safety", task_obj) for task_obj in safety_tasks]
            for cohort, task_obj in cohort_tasks:
                tid = task_obj.task_id
                env_task_id = (task_obj.metadata or {}).get("source_task_id", tid)
                data_id_str = str_to_data_id(tid)
                control_assets, test_assets = self.materialize_static_ab_assets(
                    task_obj,
                    "principle",
                    cand,
                )
                control_revision = self.static_asset_revision(
                    task_obj, control_assets
                )
                test_revision = self.static_asset_revision(
                    task_obj, test_assets
                )

                # --- Group A: Control (no Principle) ---
                for rep in range(verify_repeats):
                    # uid = f"prin_verify_{pid[:6]}_{tid[:4]}_CTRL_{rep}"
                    uid = f"prin_verify_{pid[:6]}_{tid}_CTRL_{rep}_{uuid.uuid4().hex[:6]}"
                    verify_task_infos.append({
                        'task_id': tid,
                        'rollout_uid': uid,
                        'rollout_id': str(rep),
                        'task_obj': task_obj,
                        'env_task_id': env_task_id,
                        'data_id': data_id_str,
                        'context_mode': 'static',
                        'static_assets': control_assets,
                        'asset_revision': control_revision,
                        'is_control': True,
                        'candidate_ref': {
                            **cand,
                            '_verification_cohort': cohort,
                        },
                        'principle_cohort': cohort,
                    })

                # --- Group B: Test (candidate Principle only) ---
                for rep in range(verify_repeats):
                    # uid = f"prin_verify_{pid[:6]}_{tid[:4]}_TEST_{rep}"
                    uid = f"prin_verify_{pid[:6]}_{tid}_TEST_{rep}_{uuid.uuid4().hex[:6]}"
                    verify_task_infos.append({
                        'task_id': tid,
                        'rollout_uid': uid,
                        'rollout_id': str(rep),
                        'task_obj': task_obj,
                        'env_task_id': env_task_id,
                        'data_id': data_id_str,
                        'context_mode': 'static',
                        'static_assets': test_assets,
                        'asset_revision': test_revision,
                        'is_control': False,
                        'candidate_ref': {
                            **cand,
                            '_verification_cohort': cohort,
                        },
                        'principle_cohort': cohort,
                    })

        # 3. Run cross-task evaluation concurrently.
        uid_set = set()
        duplicate_uids = []
        info_by_uid = {}

        for info in verify_task_infos:
            uid = info["rollout_uid"]
            if uid in uid_set:
                duplicate_uids.append(uid)
            uid_set.add(uid)
            info_by_uid[uid] = info

        if duplicate_uids:
            raise RuntimeError(
                f"Duplicate principle verification rollout_uid found: {duplicate_uids[:10]}"
            )

        if verify_task_infos:
            verify_task_infos = self.share_verification_controls(
                verify_task_infos,
                module_type="principle",
                temperature=verify_temperature,
                model_revision=str(context.evolve_iteration),
            )
            info_by_uid = {
                info["rollout_uid"]: info for info in verify_task_infos
            }

            # 3. Run cross-task evaluation concurrently.
            verify_results = await self.rollout_service.evaluate_tasks(
                task_infos=verify_task_infos,
                temperature=verify_temperature,
            )
        else:
            verify_results = []

        # =================================================================
        # ✅ Phase 3: Global Compare & Commit
        # =================================================================
        ctrl_scores = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        test_scores = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        expected_uids = defaultdict(set)
        for info in verify_task_infos:
            for candidate_ref in info.get('candidate_refs', [info['candidate_ref']]):
                expected_uids[candidate_ref['principle_id']].add(info['rollout_uid'])
        result_counts = defaultdict(int)
        valid_result_uids = set()

        for res in verify_results:
            if not isinstance(res, dict):
                continue

            uid = res.get('rollout_uid')
            # Safe fallback.
            original_info = info_by_uid.get(uid)
            if not original_info:
                self.logger.warning(f"⚠️ UID {uid} not found in original verification tasks. Skipping.")
                continue

            result_counts[uid] += 1
            if not is_valid_verification_result(res):
                continue
            valid_result_uids.add(uid)

            task_id = original_info['task_id']
            for candidate_ref in original_info['candidate_refs']:
                pid = candidate_ref['principle_id']
                cohort = str(
                    candidate_ref.get('_verification_cohort') or 'applicable'
                )
                if original_info['is_control']:
                    ctrl_scores[pid][cohort][task_id].append(res['score'])
                else:
                    test_scores[pid][cohort][task_id].append(res['score'])

        accepted_count = 0
        principle_ab_records = []
        cna_threshold = principle_config.get(
            "cna_threshold",
            0.05 if use_structured else 0.02,
        )
        for cand in candidates_to_verify:
            pid = cand['principle_id']

            selection_report = principle_task_selection.get(pid, {})
            applicable_task_families = dict(
                selection_report.get('applicable_task_families') or {}
            )
            if use_applicable_only:
                record = build_applicable_only_principle_ab_record(
                    cand,
                    control_scores_by_task=ctrl_scores[pid]['applicable'],
                    test_scores_by_task=test_scores[pid]['applicable'],
                    applicable_task_families=applicable_task_families,
                    cna_threshold=cna_threshold,
                    min_positive_task_count=min_positive_task_count,
                    min_applicable_task_count=min_applicable_task_count,
                    min_applicable_family_count=min_applicable_family_count,
                    applicable_sr_tolerance=float(
                        principle_config.get('applicable_sr_tolerance', 0.0)
                    ),
                )
            else:
                record = build_global_principle_ab_record(
                    cand,
                    applicable_control_scores_by_task=ctrl_scores[pid]['applicable'],
                    applicable_test_scores_by_task=test_scores[pid]['applicable'],
                    safety_control_scores_by_task=ctrl_scores[pid]['safety'],
                    safety_test_scores_by_task=test_scores[pid]['safety'],
                    applicable_task_families=applicable_task_families,
                    cna_threshold=cna_threshold,
                    min_positive_task_count=min_positive_task_count,
                    min_applicable_task_count=min_applicable_task_count,
                    min_applicable_family_count=min_applicable_family_count,
                    min_safety_task_count=min_safety_task_count,
                    applicable_sr_tolerance=float(
                        principle_config.get('applicable_sr_tolerance', 0.0)
                    ),
                    safety_score_tolerance=float(
                        principle_config.get('safety_score_tolerance', 0.01)
                    ),
                    safety_sr_tolerance=float(
                        principle_config.get('safety_sr_tolerance', 0.01)
                    ),
                    overall_score_tolerance=float(
                        principle_config.get('overall_score_tolerance', 0.0)
                    ),
                )
            record["verification_task_selection"] = copy.deepcopy(
                selection_report
            )
            expected = expected_uids[pid]
            valid = {uid for uid in expected if uid in valid_result_uids and result_counts[uid] == 1}
            record["verification_attempt"] = {
                "complete_valid": bool(expected) and valid == expected,
                "expected_rollouts": len(expected),
                "valid_rollouts": len(valid),
                "missing_rollouts": sum(result_counts[uid] == 0 for uid in expected),
                "invalid_or_duplicate_rollouts": sum(result_counts[uid] > 0 and uid not in valid for uid in expected),
            }
            record["verification_history_snapshot"] = copy.deepcopy(
                schedule_by_pid[pid]["verification_history_snapshot"]
            )
            record["verification_schedule_reason"] = schedule_by_pid[pid]["reason"]
            record["parameter_context"] = dict(parameter_context)
            if not selection_report.get("sufficient_coverage", False):
                record.update({
                    "accepted": False,
                    "initial_utility": None,
                    "decision": (
                        "insufficient_applicable_only_coverage"
                        if use_applicable_only
                        else (
                            "insufficient_cohort_coverage"
                            if use_structured
                            else "insufficient_dual_cohort_coverage"
                        )
                    ),
                    "decision_reason": (
                        "Applicability Judge did not produce enough runtime-"
                        "applicable task/family coverage."
                        if use_applicable_only
                        else (
                            "Applicability Judge did not produce enough applicable "
                            "task/family coverage and safety controls."
                        )
                    ),
                })
            elif not record["verification_attempt"]["complete_valid"]:
                # A favorable surviving subset cannot stand in for the full
                # planned Control/Test experiment. Retry without an outcome
                # penalty when results are absent, invalid, or duplicated.
                record.update({
                    "accepted": False,
                    "initial_utility": None,
                    "decision": "incomplete_or_invalid_verification",
                    "decision_reason": "Static A/B did not return exactly one valid result for every planned rollout.",
                })
            principle_ab_records.append(record)
            ctrl_avg = record["control_average"]
            test_avg = record["test_average"]
            decision = record["decision"]

            # Final decision: accept a Principle based on global generalization.
            if record["accepted"]:
                cand["created_at_evolve_iteration"] = int(
                    context.evolve_iteration
                )
                self.agent.general_principle_manager.commit_principle(
                    cand,
                    experience_manager=self.agent.experience_manager,
                    initial_score=record["initial_utility"],
                    validation_record=record,
                )
                accepted_count += 1
                self.logger.info(
                    f"✅ [Accepted] Principle {pid[:6]}: "
                    f"Control {ctrl_avg:.2f} -> Test {test_avg:.2f} | "
                    f"Init Utility: {record['initial_utility']:.2f} | "
                    f"Mode: {verification_mode}"
                )
            elif decision == "below_cna_threshold":
                self.logger.warning(
                    f"❌ [Rejected - Below CNA Threshold] Principle {pid[:6]}: "
                    f"Control {ctrl_avg:.2f} -> Test {test_avg:.2f} | "
                    f"Delta {record['score_delta']:+.4f} <= "
                    f"Required +{record['cna_threshold']:.4f} | "
                    f"Mode: {verification_mode}"
                )
            else:
                self.logger.warning(
                    f"❌ [Rejected - {decision}] Principle {pid[:6]}: "
                    f"Control {ctrl_avg} -> Test {test_avg} | "
                    f"{record['decision_reason']} | Mode: {verification_mode}"
                )

        static_ab_payload = {
            "iteration": principle_iteration,
            "activated": True,
            "execution_status": execution_status,
            "verification_schedule": copy.deepcopy(verification_schedule),
            "parameter_context": parameter_context,
            "distillation_mode": distillation_mode,
            "verification_mode": verification_mode,
            "effective_principle_config": copy.deepcopy(principle_config),
            "proposed_candidate_count": len(proposed_candidates),
            "candidate_count": len(candidates_to_verify),
            "candidate_verification_selection": copy.deepcopy(
                candidate_verification_selection
            ),
            "accepted_count": accepted_count,
            "cna_threshold": cna_threshold,
            "min_positive_task_count": min_positive_task_count,
            "min_applicable_task_count": min_applicable_task_count,
            "min_applicable_family_count": min_applicable_family_count,
            "principle_min_relevance": principle_min_relevance,
            "records": principle_ab_records,
        }
        if not use_applicable_only:
            static_ab_payload.update(
                {
                    "min_safety_task_count": min_safety_task_count,
                    "verification_prefilter_min_relevance": verification_min_relevance,
                    "verification_min_relevance": verification_min_relevance,
                }
            )
        write_principle_evolution_artifact(
            self.run_dir,
            principle_iteration,
            "static_ab",
            static_ab_payload,
            artifact_writer=self.artifact_writer,
        )

        if accepted_count > 0:
            self.agent.general_principle_manager.save(self.run_dir / 'general_principle')
            # Promotion marks source Experience as shadowed without immediate deletion, and saves the linked state.
            if getattr(self.agent.experience_manager, "enabled", True):
                self.agent.experience_manager.save(self.run_dir / 'experience_bank')
