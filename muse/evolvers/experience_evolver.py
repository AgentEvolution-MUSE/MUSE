from __future__ import annotations

from collections import defaultdict
import json

from .base import ComponentEvolver, EvolutionRunContext, str_to_data_id


def resolve_candidate_task(tid, *, task_map, rollout_results):
    """Resolve a candidate task from the immutable pool or rollout payload."""
    task_obj = task_map.get(tid)
    if task_obj is not None:
        return task_obj
    for result in rollout_results.get(tid, ()):
        task_obj = result.get("task_obj") if isinstance(result, dict) else None
        if task_obj is not None:
            return task_obj
    return None


class ExperienceEvolver(ComponentEvolver):
    """Generate, verify, and commit Experience candidates."""

    @staticmethod
    def is_synthetic_task(task_obj):
        """Classify the generating task from explicit provenance metadata."""
        task_id = str(getattr(task_obj, "task_id", "") or "").strip()
        source_task_id = str(
            (getattr(task_obj, "metadata", None) or {}).get(
                "source_task_id"
            )
            or ""
        ).strip()
        return bool(source_task_id and source_task_id != task_id)

    def synthetic_success_threshold(self) -> float:
        """Reuse the supervision pool's local-success definition."""
        return float(
            self.config.get("supervision_generator", {})
            .get("soft_pool_lifecycle", {})
            .get("success_score_threshold", 0.6)
        )

    @staticmethod
    def resolve_replacement_target(candidate, experiences):
        """Resolve a replacement against the current bank by stable ID."""
        target_experience_id = str(candidate.get("target_memory_id") or "")
        return next(
            (
                experience
                for experience in experiences
                if str(experience.get("experience_id"))
                == target_experience_id
            ),
            None,
        )

    @staticmethod
    def _acceptance_basis(decision):
        """Record whether acceptance came from efficiency or outcome evidence."""
        if decision in {"high_efficiency", "efficiency_tiebreak"}:
            return "efficiency_only"
        if decision == "synthetic_outcome_gain":
            return "synthetic_outcome_gain"
        return "outcome_gain"

    @classmethod
    def record_static_ab_acceptance(cls, candidate, decision):
        """Persist the A/B evidence basis before the candidate is committed."""
        metadata = candidate.setdefault("metadata", {})
        static_ab = metadata.setdefault("static_ab", {})
        static_ab["acceptance_basis"] = cls._acceptance_basis(decision)

    def materialize_static_ab_assets(
        self,
        task_obj,
        candidate_type,
        candidate,
        *,
        current_asset=None,
    ):
        """Freeze one dynamic snapshot for new or replacement Experience A/B."""
        if current_asset is None:
            return super().materialize_static_ab_assets(
                task_obj,
                candidate_type,
                candidate,
            )

        from muse.symbolic_integration.static_verification import (
            build_replacement_ab_assets,
        )

        query = self.agent.symbolic_integration_manager.extract_task_query(
            task_obj, None
        )
        base_assets, _trace = (
            self.agent.symbolic_integration_manager.materialize_dynamic_assets(
                query,
                self.agent.experience_manager,
                self.agent.general_principle_manager,
                self.agent.functional_toolset_manager,
            )
        )
        return build_replacement_ab_assets(
            base_assets,
            candidate_type,
            current_asset,
            candidate,
        )

    async def propose_candidates(self, balanced_results):
        manager = self.agent.experience_manager
        requests = []
        inputs = []
        for task_id, results in balanced_results.items():
            initial_score = sum(result["score"] for result in results) / len(results)
            if initial_score >= 0.99:
                continue
            messages = manager.generator.prepare_request(task_id, results)
            if messages is None:
                continue
            inputs.append((task_id, results))
            requests.append(list(messages))

        candidates = []
        if not requests:
            return candidates
        outputs = await self.agent.async_batch_inference(requests)
        for (task_id, trajectories), output in zip(inputs, outputs):
            if isinstance(output, Exception):
                self.logger.error(
                    f"Experience generation failed for {task_id}: {output}"
                )
                continue
            generated = manager.generator.parse_output(str(output))
            for candidate in manager.propose_new_experiences(
                task_id,
                trajectories,
                generated_experiences=generated,
            ):
                candidates.append((task_id, candidate))
        return candidates

    async def audit_synthetic_candidates(self, candidates, task_map, rollout_results):
        from muse.experience.synthetic_guard import (
            constraint_messages, audit_constraint_batch, is_synthetic_content,
        )
        requests, pending = [], []
        guarded_ids = set()
        for tid, candidate in candidates:
            task = resolve_candidate_task(tid, task_map=task_map, rollout_results=rollout_results)
            target = self.resolve_replacement_target(
                candidate, self.agent.experience_manager.experiences
            ) if candidate.get("candidate_kind") == "replacement" else None
            if not (self.is_synthetic_task(task) or is_synthetic_content(candidate)
                    or (target is not None and is_synthetic_content(target))):
                continue
            metadata = candidate.setdefault("metadata", {})
            metadata["synthetic_content"] = True
            metadata["content_source_task_id"] = tid
            query = str(getattr(task, "query", "") or "")
            guarded_ids.add(id(candidate))
            pending.append((candidate, query))
            requests.append(constraint_messages(query, candidate))
        if not requests:
            return candidates
        max_tokens = int(getattr(self, "config", {}).get("experience", {}).get(
            "synthetic_constraint_audit_max_tokens", 768))
        if max_tokens <= 0:
            raise ValueError("synthetic_constraint_audit_max_tokens must be positive")
        audits = await audit_constraint_batch(self.agent, requests, pending, max_tokens=max_tokens)
        passed_ids = set()
        for (candidate, query), audit in zip(pending, audits):
            candidate["metadata"]["synthetic_constraint_audit"] = audit
            audit_record = {
                "experience_id": candidate.get("experience_id"),
                "source_task_id": candidate.get("source_task_id"),
                "when_to_use": candidate.get("when_to_use"),
                "content": candidate.get("content"), "audit": audit,
            }
            audit_path = self.run_dir / "experience" / "synthetic_constraint_audit.jsonl"
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(audit_record, ensure_ascii=False) + "\n")
            if audit["valid"] and audit["decision"] == "pass":
                passed_ids.add(id(candidate))
        return [(tid, candidate) for tid, candidate in candidates
                if id(candidate) not in guarded_ids or id(candidate) in passed_ids]

    async def evolve(self, rollout_results, context: EvolutionRunContext):
        """
        [Strict A/B Testing Verification]
        1. Collect failed tasks through rollout.
        2. Propose Candidates
        3. A/B Test (Control: No Exp vs Test: 1 Exp)
        4. Commit IF Test > Control
        """
        from muse.experience.experience_policy import (
            evaluate_experience_candidate,
            evaluate_synthetic_experience_admission,
        )
        from muse.utils import balance_and_pad_batch

        task_pool = list(context.task_pool)
        # Utility and frequency were already updated once at the end of this
        # training rollout. Prune here before proposing new candidates.
        self.agent.experience_manager.prune_experiences()

        self.agent.experience_manager.save(self.run_dir / 'experience_bank')



        # =================================================================
        # 🧠 Phase 1: Propose Candidates
        # =================================================================

        symbolic_threshold = self.config.get("experience", {}).get("propose_threshold", 0.5)
        balanced_results = balance_and_pad_batch(
            rollout_results,
            target_size=self.config.get("training", {}).get("group_size", 4),
            mode='symbolic', # Strict mode: discard if no success exists.
            symbolic_threshold=symbolic_threshold
        )
        valid_tasks_count = len(balanced_results)
        self.logger.info(f"🧠 [Experience] {valid_tasks_count} tasks passed Strict Filter (Success required).")

        if valid_tasks_count == 0:
            self.logger.warning(f"No successful tasks found for experience extraction. Skipping.")
            return

        candidates_to_verify = []
        target_task_ids = list(balanced_results.keys())

        self.logger.info(f"Phase 1: Proposing experiences from {len(target_task_ids)} tasks...")
        candidates_to_verify = await self.propose_candidates(
            balanced_results
        )

        candidates_to_verify = await self.audit_synthetic_candidates(
            candidates_to_verify, {task.task_id: task for task in task_pool}, rollout_results
        )

        if not candidates_to_verify:
            self.logger.info(f"🧠 [Experience] No valuable candidates proposed.")
            return

        self.logger.info(f"Phase 1 Complete. Proposed {len(candidates_to_verify)} new experiences.")

        # =================================================================
        # 🧪 Phase 2: Strict A/B Verification
        # =================================================================

        self.logger.info(f"🧪 Phrase 2: [A/B Verification] Testing {len(candidates_to_verify)} candidates via Strict A/B Control...")

        # 2. Build A/B evaluation tasks (Control & Test).
        verify_task_infos = []
        verify_repeats = self.config.get("experience", {}).get("verify_repeats", 4)  # Run Control 4 times and Test 4 times.
        rag_cfg = self.agent.symbolic_integration_manager.get_rag_injection_config()
        verify_temperature = self.config.get("experience", {}).get("verify_temperature", 0.3)
        task_map = {task.task_id: task for task in task_pool}
        skipped_candidates = {}

        for tid, cand in candidates_to_verify:
            task_obj = resolve_candidate_task(
                tid,
                task_map=task_map,
                rollout_results=rollout_results,
            )
            if task_obj is None:
                skipped_candidates[cand["experience_id"]] = "missing_task_object"
                self.logger.warning(
                    f"Experience candidate {cand.get('experience_id', '')} "
                    f"has no task object for {tid}; skipping A/B verification."
                )
                continue

            task_obj = self.with_rollout_query(
                task_obj, rollout_results.get(tid, ())
            )
            is_synthetic = self.is_synthetic_task(task_obj)

            if is_synthetic:
                assert (task_obj is not None) and (tid != (task_obj.metadata or {}).get("source_task_id", task_obj.task_id)), f"task obj is None or syththetic env_id broken: tid {tid} env_task_id {(task_obj.metadata or {}).get('source_task_id', task_obj.task_id)}"

            current_experience = None
            if cand.get("candidate_kind") == "replacement":
                current_experience = self.resolve_replacement_target(
                    cand,
                    self.agent.experience_manager.experiences,
                )
                if current_experience is None:
                    skipped_candidates[cand["experience_id"]] = "missing_replacement_target"
                    self.logger.warning(
                        f"[Experience A/B] Replacement target missing: "
                        f"{cand.get('target_memory_id')}; candidate skipped."
                    )
                    continue

            control_assets, test_assets = self.materialize_static_ab_assets(
                task_obj,
                "experience",
                cand,
                current_asset=current_experience,
            )
            control_revision = self.static_asset_revision(
                task_obj, control_assets
            )
            test_revision = self.static_asset_revision(task_obj, test_assets)
            for rep in range(verify_repeats):
                uid = f"exp_verify_{cand['experience_id'][:6]}_CTRL_{rep}"
                verify_task_infos.append({
                    'task_id': tid,
                    'rollout_uid': uid,
                    'rollout_id':str(rep),
                    'task_obj': task_obj,
                    'env_task_id': (task_obj.metadata or {}).get("source_task_id", task_obj.task_id),
                    'data_id': str_to_data_id(task_obj.task_id),
                    'context_mode': 'static',
                    'static_assets': control_assets,
                    'asset_revision': control_revision,
                    'is_control': True,    # Mark as baseline.
                    'candidate_ref': cand
                })

            for rep in range(verify_repeats):
                uid = f"verify_{cand['experience_id'][:6]}_TEST_{rep}"
                verify_task_infos.append({
                    'task_id': tid,
                    'rollout_uid': uid,
                    'rollout_id':str(rep),
                    'task_obj': task_obj,
                    'env_task_id': (task_obj.metadata or {}).get("source_task_id", tid),
                    'data_id': str_to_data_id(tid),
                    'context_mode': 'static',
                    'static_assets': test_assets,
                    'asset_revision': test_revision,
                    'is_control': False,   # Mark as treatment.
                    'candidate_ref': cand
                })

        # 3. Evaluate Control and Test concurrently to maximize GPU concurrency.
        verify_task_infos = self.share_verification_controls(
            verify_task_infos,
            module_type="experience",
            temperature=verify_temperature,
            model_revision=str(context.evolve_iteration),
        )
        info_by_uid = {info["rollout_uid"]: info for info in verify_task_infos}
        verify_results = (
            await self.rollout_service.evaluate_tasks(
                task_infos=verify_task_infos,
                temperature=verify_temperature,
            )
            if verify_task_infos else []
        )

        # =================================================================
        # ✅ Phase 3: Compare & Commit
        # =================================================================

        # 4. Compare group A and group B scores strictly.
        ctrl_scores = defaultdict(list)
        test_scores = defaultdict(list)
        ctrl_steps = defaultdict(list)  # Record control-group step counts.
        test_steps = defaultdict(list)  # Record test-group step counts.

        for res in verify_results:
            uid = res['rollout_uid']
            # [Fix] Handle None to prevent unexpected crashes.
            original_info = info_by_uid.get(uid)
            if not original_info:
                self.logger.warning(f"⚠️ UID {uid} not found in original verification tasks. Skipping.")
                continue
            traj = res.get('trajectory', [])
            step_count = sum(1 for msg in traj if isinstance(msg, dict) and msg.get('role') == 'assistant')

            for candidate_ref in original_info['candidate_refs']:
                experience_id = candidate_ref['experience_id']
                if original_info['is_control']:
                    ctrl_scores[experience_id].append(res['score'])
                    ctrl_steps[experience_id].append(step_count)
                else:
                    test_scores[experience_id].append(res['score'])
                    test_steps[experience_id].append(step_count)

        accepted_count = 0
        verification_records = []
        experience_config = self.config.get("experience", {})
        cna_threshold = experience_config.get("cna_threshold", 0.15)
        efficiency_tie_threshold = experience_config.get("efficiency_tie_threshold", 0.03)
        synthetic_success_threshold = self.synthetic_success_threshold()
        for tid, cand in candidates_to_verify:
            experience_id = cand['experience_id']
            skip_reason = skipped_candidates.get(experience_id)
            if skip_reason:
                verification_records.append({
                    "experience_id": experience_id, "source_task_id": tid,
                    "text": cand.get("content", ""), "control_average": None,
                    "test_average": None, "score_delta": None,
                    "control_runs": 0, "test_runs": 0,
                    "decision": "verification_skipped",
                    "decision_reason": skip_reason, "accepted": False,
                })
                continue

            # Compute the mean score for each group.
            c_scores = ctrl_scores[experience_id]
            t_scores = test_scores[experience_id]
            ctrl_avg = sum(c_scores) / len(c_scores) if c_scores else None
            test_avg = sum(t_scores) / len(t_scores) if t_scores else None
            if not c_scores or not t_scores or len(c_scores) != len(t_scores):
                reason = (
                    "Control and Test require equal nonzero rollout counts; "
                    f"received control={len(c_scores)}, test={len(t_scores)}."
                )
                verification_records.append({
                    "experience_id": experience_id, "source_task_id": tid,
                    "text": cand.get("content", ""),
                    "control_average": ctrl_avg, "test_average": test_avg,
                    "score_delta": None,
                    "control_runs": len(c_scores), "test_runs": len(t_scores),
                    "decision": "incomplete_verification",
                    "decision_reason": reason, "accepted": False,
                })
                self.logger.warning(
                    f"[Experience A/B] {experience_id} verification incomplete: {reason}"
                )
                continue

            c_steps, t_steps = ctrl_steps[experience_id], test_steps[experience_id]
            ctrl_avg_steps = sum(c_steps) / len(c_steps) if c_steps else 0.0
            test_avg_steps = sum(t_steps) / len(t_steps) if t_steps else 0.0
            cand.setdefault("metadata", {})
            cand["metadata"]["static_ab"] = {
                "control_score": ctrl_avg,
                "test_score": test_avg,
                "control_avg_steps": ctrl_avg_steps,
                "test_avg_steps": test_avg_steps,
                "verification_count": min(len(c_scores), len(t_scores)),
            }



            # Final decision logic.
            # if ctrl_avg >= 0.99:
            #     # self.logger.warning(f"❌ [Rejected] Exp for Task {tid}: Control Score {ctrl_avg:.2f} is already perfect. Experience is redundant.")
            #     if test_avg >= 0.99:
            #         # Test also has a perfect score, so the experience caused no adverse effects.
            #         # Optionally compare average step counts here if recorded.
            #         # Retain this experience as protection against forgetting, with a low initial utility score.
            #         initial_cna_score = 0.1 # Small base score: currently redundant but potentially useful later.
            #         self.agent.experience_manager.commit_experience(cand, initial_score=initial_cna_score)
            #         accepted_count += 1
            #         self.logger.info(f"🛡️ [Kept for Anti-Forgetting] Exp for Task {tid}: Control {ctrl_avg:.2f} -> Test {test_avg:.2f} | Init Utility: {initial_cna_score:.2f}")
            #     else:
            #         # Control is perfect, but adding experience reduces the Test score through interference/hallucination.
            #         self.logger.warning(f"❌ [Rejected - Harmful] Exp for Task {tid}: Control {ctrl_avg:.2f} -> Test {test_avg:.2f}. Experience degraded performance!")
            decision, initial_cna_score = evaluate_experience_candidate(
                ctrl_avg,
                test_avg,
                ctrl_avg_steps,
                test_avg_steps,
                cna_threshold,
                efficiency_tie_threshold,
            )
            cand["created_at_evolve_iteration"] = int(
                context.evolve_iteration
            )
            self.record_static_ab_acceptance(cand, decision)
            record = {
                "experience_id": experience_id, "source_task_id": tid,
                "text": cand.get("content", ""),
                "control_average": ctrl_avg, "test_average": test_avg,
                "score_delta": test_avg - ctrl_avg, "decision": decision,
                "control_runs": len(c_scores), "test_runs": len(t_scores),
                "accepted": False,
            }
            verification_records.append(record)

            task_obj = resolve_candidate_task(
                tid,
                task_map=task_map,
                rollout_results=rollout_results,
            )
            if self.is_synthetic_task(task_obj):
                admission = evaluate_synthetic_experience_admission(
                    decision,
                    c_scores,
                    t_scores,
                    synthetic_success_threshold=(
                        synthetic_success_threshold
                    ),
                    strict_completion_threshold=1.0,
                )
                static_ab = cand["metadata"]["static_ab"]
                static_ab.update(admission.metrics)
                static_ab.update(
                    {
                        "synthetic_task": True,
                        "base_decision": decision,
                        "admission_decision": (
                            "accepted" if admission.accepted else "rejected"
                        ),
                        "admission_reason": admission.reason,
                    }
                )
                if not admission.accepted:
                    record["decision_reason"] = admission.reason
                    record["decision"] = "synthetic_admission_rejected"
                    self.logger.warning(
                        "❌ [Rejected - Synthetic Dual Threshold] "
                        f"Exp for Task {tid}: {admission.reason} | "
                        f"Control {ctrl_avg:.2f} -> Test {test_avg:.2f}"
                    )
                    continue
                decision = "synthetic_outcome_gain"
                initial_cna_score = min(
                    1.0,
                    max(
                        0.0,
                        (test_avg - ctrl_avg) / max(1e-12, 1.0 - ctrl_avg),
                    ),
                )
                self.record_static_ab_acceptance(cand, decision)

            record["decision"] = decision
            record["accepted"] = decision in {"high_efficiency", "efficiency_tiebreak", "score_gain", "synthetic_outcome_gain"}
            if decision == "high_efficiency":
                self.agent.experience_manager.commit_experience(cand, initial_score=initial_cna_score)
                accepted_count += 1
                self.logger.info(f"⚡ [Accepted - High Efficiency] Exp for Task {tid}: Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} | Init Utility: {initial_cna_score:.2f}")
            elif decision == "efficiency_tiebreak":
                self.agent.experience_manager.commit_experience(cand, initial_score=initial_cna_score)
                accepted_count += 1
                self.logger.info(f"⚖️ [Accepted - Tiebreaker Win] Exp for Task {tid}: Score {ctrl_avg:.2f} ≈ {test_avg:.2f}, but Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} | Init Utility: {initial_cna_score:.2f}")
            elif decision == "tie_without_efficiency":
                self.logger.warning(f"❌ [Rejected - Tie] Exp for Task {tid}: Score {ctrl_avg:.2f} ≈ {test_avg:.2f}, Steps {ctrl_avg_steps:.1f} -> {test_avg_steps:.1f} (No efficiency gain)")
            elif decision in {"score_gain", "synthetic_outcome_gain"}:
                self.agent.experience_manager.commit_experience(cand, initial_score=initial_cna_score)
                accepted_count += 1
                self.logger.info(f"✅ [Accepted] Exp for Task {tid}: Control {ctrl_avg:.2f} -> Test {test_avg:.2f} | Init Utility: {initial_cna_score:.2f}. Exps: [When: {cand['when_to_use']}. Content: {cand['content'][:50] + '...' + cand['content'][-50:]}]")
            else:
                self.logger.warning(f"❌ [Rejected] Exp for Task {tid}: Control {ctrl_avg:.2f} -> Test {test_avg:.2f} (No marginal improvement)")

        if accepted_count > 0:
            self.agent.experience_manager.save(self.run_dir / 'experience_bank')

        report = {"candidate_count": len(candidates_to_verify), "accepted_count": accepted_count,
                  "records": verification_records}
        artifact_path = self.run_dir / "experience" / "evolution" / f"iteration_{context.evolve_iteration}_static_ab.json"
        if self.artifact_writer is not None:
            self.artifact_writer.submit_json(artifact_path, report)
        else:
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
