import asyncio
import copy
from concurrent.futures import as_completed, wait, FIRST_COMPLETED, ALL_COMPLETED
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from muse.rollout_manager.base import BaseRolloutManager

from muse.agents import MUSEAgent
from muse.env_manager import MUSEEnvironmentManager
from muse.supervision_generator import SupervisionGenerationManager

from muse.legacy.schema.task import Task
import time


class SyncRolloutManager(BaseRolloutManager):
    """
    Synchronous/chunked batch rollout manager.
    Apply lock-step execution: wait for every environment in the batch to complete one step
    before batching them for vLLM inference.
    """
    def __init__(self, config: Dict, agent: MUSEAgent, env_manager: MUSEEnvironmentManager, supervision_generation_manager: SupervisionGenerationManager = None, run_dir: Optional[str] = None):
        super().__init__(config, agent, env_manager, supervision_generation_manager, run_dir=run_dir)

    async def async_run_rollout(
        self,
        task_infos: List[Dict],
        is_eval: bool = False,
        pbar: Optional[tqdm] = None,
        temperature: Optional[float] = None,
    ) -> List[Dict]:
        """Run the synchronous state machine outside the Evolver event loop."""
        return await asyncio.to_thread(
            self.run_rollout,
            task_infos,
            is_eval=is_eval,
            pbar=pbar,
            temperature=temperature,
        )

    def probe_inference_backend(
        self, *, timeout_seconds: Optional[float] = None
    ) -> None:
        """Sample from the Agent-owned backend after checkpoint recovery."""
        from muse.rollout_runtime.contracts import InferenceKind
        from muse.rollout_runtime.runtime_config import AsyncRolloutRuntimeConfig

        timeout = (
            min(30.0, AsyncRolloutRuntimeConfig.from_config(self.config).inference_timeout_seconds)
            if timeout_seconds is None else float(timeout_seconds)
        )
        if timeout <= 0:
            raise ValueError("inference health-probe timeout must be positive")
        prompt_ids = list(self.agent.tokenizer.encode("health", add_special_tokens=True))
        if not prompt_ids:
            raise RuntimeError("inference health probe could not construct a token prompt")

        sampling_params = self.agent.sampling_params.clone()
        sampling_params.max_tokens = 1
        sampling_params.temperature = 0.0

        async def probe():
            await asyncio.wait_for(
                self.agent.inference_runtime.async_generate(
                    [prompt_ids],
                    sampling_params,
                    kind=InferenceKind.ACTION,
                    metadata=[{"priority": 0, "health_probe": True}],
                ),
                timeout=timeout,
            )

        self.agent.inference_runtime.run_sync(probe())

    def run_rollout(self, task_infos: List[Dict], is_eval: bool = False, pbar: Optional[tqdm] = None, temperature: Optional[float] = None) -> List[Dict]:
        """
        [Core Engine] Batch Rollout accepting rich Task metadata.

        Args:
            task_infos: List[Dict], with each element containing:
                {
                    'task_id': str,       # Agent context and logging (may be synth_xxx)
                    'task_obj': Task,     # Agent context; synthetic tasks override .query
                    'env_task_id': str,   # Optional create_instance ID; synthetic tasks specify source_task_id
                    'data_id': int/str,   # GRPO grouping
                    'rollout_id': str     # Distinguishes samples within the same group
                    'rollout_uid': str    # Unique rollout identifier
                }
        Return:
            List[ResultDict]
        """
        batch_size = len(task_infos)
        self.logger.info(f"Starting synchronized batch rollout for {batch_size} tasks...")

        # [Unified key] rollout_uid identifies subsequent inference and interaction
        rollout_uids = [info['rollout_uid'] for info in task_infos]

        # task_ids = [info['task_id'] for info in task_infos]

        # --- Phase 1: Initialization ---
        state = self._init_rollout_phase(task_infos, is_eval=is_eval)

        if not any(state['active_mask']):
            self.logger.warning(f"No active tasks to execute after init.")
            return state['final_results']

        # --- Phase 2: Interaction Loop ---
        step = 0
        try:
            while any(state['active_mask']) and step < self.max_interaction_steps:
                # 1. Select active tasks
                active_indices = [i for i, m in enumerate(state['active_mask']) if m]
                if not active_indices: break

                # active_task_ids = [task_ids[i] for i in active_indices]
                active_uids = [rollout_uids[i] for i in active_indices]

                # 2. Inference (LLM)
                # actions = self._inference_phase(active_task_ids, is_eval)
                actions = self._inference_phase(active_uids, is_eval, temperature=temperature)
                if not actions: break

                # 3. Submission (Env)
                action_map = {idx: act for idx, act in zip(active_indices, actions)}
                step_futures, step_retries = self._submission_phase(
                    action_map, active_indices, state, task_infos, is_eval=is_eval
                )

                # 4. Block for feedback, with retries
                self._feedback_phase(
                    step_futures, step_retries, action_map,
                    state, task_infos, is_eval, pbar
                )

                step += 1

        finally:
            # --- Phase 3: fallback cleanup ---
            self._cleanup_phase(state, task_infos, is_eval, pbar)

        return state['final_results']

    # ------------------------------------------------------------------------
    # Internal subroutines (ported directly from the original Engine)
    # ------------------------------------------------------------------------

    def _init_rollout_phase(self, task_infos: List[Dict], is_eval: bool = False) -> Dict[str, Any]:
        batch_size = len(task_infos)
        task_ids = [info['task_id'] for info in task_infos]
        env_task_ids = [info.get('env_task_id', info['task_id']) for info in task_infos]

        init_futures = self.env_manager.batch_env_init(env_task_ids)
        init_results = [None] * batch_size

        done, not_done = wait(init_futures, timeout=120, return_when=ALL_COMPLETED)

        for i, f in enumerate(init_futures):
            if f in done:
                try:
                    init_results[i] = f.result()
                except Exception as e:
                    err_msg = repr(e)
                    self.logger.error(f"Init failed for task {task_ids[i]}: {err_msg}")
                    init_results[i] = {"instance_id": None, "error": err_msg}
            else:
                # After 120 seconds, classify unfinished work as deadlocked/queued; never wait indefinitely
                err_msg = "TimeoutError: Future did not complete within 120s (possible thread pool deadlock)."
                self.logger.error(f"Init TIMEOUT for task {task_ids[i]}: {err_msg}")
                init_results[i] = {"instance_id": None, "error": err_msg}
        # try:
        #     init_results = [f.result(timeout=60) for f in init_futures]
        # except Exception as e:
        #     self.logger.error(f"Critical Error during Batch Init: {e}")
        #     init_results = [{"instance_id": None, "error": str(e)} for _ in task_ids]
        # init_results = []
        # for i, f in enumerate(init_futures):
        #     try:
        #         res = f.result(timeout=300)
        #         init_results.append(res)
        #     except Exception as e:
        #         err_msg = repr(e) # Capture the actual TimeoutError representation
        #         self.logger.error(f"Init failed for task {env_task_ids[i]}: {err_msg}")
        #         init_results.append({"instance_id": None, "error": err_msg})

        instance_ids = [r.get("instance_id", None) for r in init_results]
        final_results = [None] * batch_size
        trajectories = [[] for _ in range(batch_size)]
        task_queries = [""] * batch_size

        for i, info in enumerate(task_infos):
            tid = info['task_id']
            uid = info['rollout_uid']

            context_mode = info.get('context_mode', 'dynamic')
            static_assets = info.get('static_assets', None)

            if instance_ids[i]:
                # self.agent.reset(tid)
                self.agent.reset(uid)
                env_init_state = init_results[i].get("state", [])
                task_obj: Task = info.get('task_obj', None)

                is_synthetic = (
                    task_obj is not None
                    and (task_obj.metadata or {}).get("source_task_id") is not None
                    and (getattr(task_obj, "query", None) or "").strip() != ""
                )

                self.agent.init_task_context(
                    uid=uid,
                    task_id=tid,
                    env_init_state=env_init_state,
                    data_id=str(info.get('data_id', 0)),
                    rollout_id=str(info.get('rollout_id', 0)),
                    task_obj=task_obj,
                    is_eval=is_eval,
                    context_mode=context_mode,
                    static_assets=static_assets,
                    symbolic_provenance_policy=info.get(
                        "symbolic_provenance_policy"
                    ),
                )
                traj_head:List[Dict] = copy.deepcopy(init_results[i]["state"])
                if is_synthetic and task_obj and (task_obj.query or "").strip():
                    # Synthetic tasks override the final environment-provided user message with task_obj.query so the rollout agent sees the synthetic query
                    if traj_head and isinstance(traj_head[-1], dict) and "content" in traj_head[-1]:
                        traj_head[-1]["content"] = (task_obj.query or "").strip()
                    else:
                        traj_head.append({"role": "user", "content": (task_obj.query or "").strip()})
                task_query = traj_head[-1]["content"]
                task_queries[i] = task_query
                trajectories[i].extend(traj_head)
            else:
                final_results[i] = {
                    "task_id": tid, "score": 0.0, "success": False,
                    "error": init_results[i].get("error", "Init failed"), "pseudo": False, "rollout_uid": uid,
                    "task_query": ""
                }

        active_mask = [True if iid else False for iid in instance_ids]

        for i, r in enumerate(init_results):
            if not r.get("instance_id", None):
                if final_results[i] is None:
                    final_results[i] = {
                        "task_id": task_ids[i], "score": 0.0, "success": False,
                        "trajectory": [], "training_sample": None,
                        "error": r.get("error", "Init env failed"), "pseudo": False, "rollout_uid": uid, "task_query": ""
                    }

        return {
            "instance_ids": instance_ids,
            "active_mask": active_mask,
            "trajectories": trajectories,
            "final_results": final_results,
            "task_infos": task_infos, # Allows _feedback_phase to identify synthetic tasks and score them with an LLM
            "task_queries": task_queries, # Attach to state for subsequent processing
        }

    def _inference_phase(self, active_uids: List[str], is_eval: bool, temperature: Optional[float] = None) -> Optional[List[Dict]]:
        contexts = self.agent.prepare_step(active_uids, is_eval=is_eval)
        if not contexts: return None
        generated_texts = self.agent.batch_env_inference(active_uids, is_eval=is_eval, temperature=temperature)
        if not generated_texts: return None
        return self.agent.parse_step(generated_texts, active_uids)

    def _submission_phase(self, action_map, active_indices, state, task_infos, is_eval: bool = False):
        step_futures = {}
        step_retries = {idx: 0 for idx in active_indices}
        for idx in active_indices:
            action_content = action_map[idx]
            uid = task_infos[idx]['rollout_uid']

            content_str = action_content.get('content', '')
            if not content_str or not content_str.strip():
                self.logger.warning(f"Task {uid} generated empty action. Killing.")
                self._record_task_result(
                    state, idx, task_infos[idx], score=0.0, success=False,
                    error="Empty Action", is_eval=is_eval,
                )
                continue

            iid = state['instance_ids'][idx]
            state['trajectories'][idx].append(action_content)
            future = self.env_manager.submit_step(iid, action_content)
            step_futures[future] = idx
        return step_futures, step_retries

    def _feedback_phase(self, step_futures, step_retries, action_map, state, task_infos:List[Dict], is_eval:bool, pbar:tqdm):
        STEP_TIMEOUT = self.config.get('env', {}).get('step_timeout', 30)
        MAX_RETRIES = self.config.get('env', {}).get('max_retries', 10)
        hang_count = 0

        while step_futures:
            done, _ = wait(step_futures.keys(), timeout=STEP_TIMEOUT, return_when=FIRST_COMPLETED)

            if not done:
                hang_count += 1
                self.logger.warning(f"⚠️ Vectorized rollout step timeout! {len(step_futures)} tasks are hanging. (Count: {hang_count})")
                if hang_count == 2:
                    import gc; gc.collect()
                    import torch;
                    if torch.cuda.is_available(): torch.cuda.empty_cache()

                if hang_count >= MAX_RETRIES:
                    self.logger.error(f"❌ All rollout tasks are hanging. Deadlocks detected.")
                    for f in list(step_futures.keys()):
                        g_idx = step_futures.pop(f)
                        self._record_task_result(state, g_idx, task_infos[g_idx], score=0.0, success=False, error="System Hang", is_eval=is_eval)
                        iid = state['instance_ids'][g_idx]
                        if iid: self.env_manager.submit_release(iid)
                        if pbar: pbar.update(1)
                    break
                continue

            hang_count = 0

            for future in list(done):
                global_idx = step_futures.pop(future)
                info = task_infos[global_idx]
                tid = info['task_id']
                uid = info['rollout_uid']
                iid = state['instance_ids'][global_idx]

                env_success = False
                res = {}
                try:
                    res = future.result(timeout=2)
                    if res.get('error'): raise RuntimeError(res['error'])
                    env_success = True
                except Exception as e:
                    current_retry = step_retries[global_idx]
                    if current_retry < MAX_RETRIES:
                        delay = 1 * (2 ** current_retry)
                        time.sleep(delay)
                        step_retries[global_idx] += 1
                        action_content = action_map.get(global_idx, {"content": ""})
                        new_future = self.env_manager.submit_step(iid, action_content)
                        step_futures[new_future] = global_idx
                    else:
                        self.logger.error(f"❌ Task {tid} killed after {MAX_RETRIES} retries. Reason: {e}")
                        self._record_task_result(state, global_idx, info, score=0.0, success=False, error=str(e), is_eval=is_eval)
                        if iid:
                            self.env_manager.submit_release(iid)
                            state['instance_ids'][global_idx] = None
                        if pbar: pbar.update(1)
                        import gc; gc.collect()

                if env_success:
                    try:
                        obs = res.get('state', [])
                        is_done = res.get('is_terminated', False)
                        state['trajectories'][global_idx].extend(obs)
                        self.agent.feed_observation([uid], [obs])

                        if is_done:
                            reward = res.get('reward', 0.0)
                            task_obj: Task = info.get('task_obj', None)

                            md = (task_obj.metadata or {}) if task_obj is not None else {}
                            is_synthetic = (
                                task_obj is not None
                                and (
                                    bool(md.get("is_synthetic"))
                                    or md.get("source_task_id") is not None
                                    or str(tid).startswith("synth_")
                                )
                            )
                            outcome_choice = None

                            if is_synthetic:
                                (
                                    success_judge,
                                    score_judge,
                                    outcome_choice,
                                ) = self._synthetic_task_reward(task_obj, uid)
                                reward, success = score_judge, success_judge
                            elif reward == 0 and not res.get('error'):
                                try: reward = self.env_manager.evaluate(iid)
                                except Exception: pass
                                success = reward >= 1.0
                            else:
                                success = reward >= 1.0

                            self._record_task_result(
                                state,
                                global_idx,
                                info,
                                score=reward,
                                success=success,
                                error=None,
                                is_eval=is_eval,
                                outcome_choice=outcome_choice,
                            )
                            if pbar: pbar.update(1)

                    except Exception as local_e:
                        self.logger.error(f"❌ [LOCAL_ERROR] Local logic failed for task {tid}: {local_e}", exc_info=True)
                        self._record_task_result(state, global_idx, info, score=0.0, success=False, error=f"Local Processing Error: {local_e}", is_eval=is_eval)
                        if iid:
                            self.env_manager.submit_release(iid)
                            state['instance_ids'][global_idx] = None
                        if pbar: pbar.update(1)

    def _cleanup_phase(self, state:Dict, task_infos: List[Dict], is_eval:bool, pbar:tqdm):
        """Handle timeout truncation and resource release."""
        for i, info in enumerate(task_infos):
            # 1. Handle Max Steps Reached (Timeout)
            tid = info['task_id']
            uid = info['rollout_uid']

            if state['final_results'][i] is None:
                score, success = 0.0, False
                outcome_choice = None
                task_obj: Task = info.get('task_obj')
                md = (task_obj.metadata or {}) if task_obj is not None else {}
                is_synthetic = (
                    task_obj is not None
                    and (
                        bool(md.get("is_synthetic"))
                        or md.get("source_task_id") is not None
                        or str(tid).startswith("synth_")
                    )
                )

                # Score synthetic tasks with the LLM even on timeout, avoiding anomalous rewards from mixed environment feedback
                if is_synthetic and self.supervision_generation_manager and getattr(self.supervision_generation_manager, 'task_filter', None):
                    try:
                        success, score, outcome_choice = (
                            self._synthetic_task_reward(task_obj, uid)
                        )
                    except Exception as e:
                        self.logger.warning(f"[Synthetic] LLM judge on timeout failed for {tid}: {e}, using 0")
                self._record_task_result(
                    state, i, info, score=score, success=success,
                    error="Max steps reached", is_eval=is_eval, is_timeout=True,
                    outcome_choice=outcome_choice,
                )
                if pbar: pbar.update(1)

            # 2. Release Env Instance
            if state['instance_ids'][i]:
                # self.thread_pool.submit(self.env_client.release_instance, state['instance_ids'][i])
                self.env_manager.submit_release(state['instance_ids'][i])
                state['instance_ids'][i] = None

            # 3. Cleanup Agent Experience
            # Perform fallback cleanup regardless of whether an earlier phase called pop
            # Assume cleanup_task is idempotent (repeated calls do not raise errors)
            self.agent.cleanup_task(uid)

    def _record_task_result(
        self,
        state,
        idx,
        info: Dict,
        score,
        success,
        error,
        is_eval,
        is_timeout=False,
        outcome_choice=None,
    ):
        """
        Shared result-recording function:
        1. Update active_mask
        2. Set reward
        3. Extract the training sample
        4. Write to final_results
        5. Release the environment instance (optional: usually mark it here and release safely during cleanup, or release immediately for efficiency)
        """
        # Mark inactive
        state['active_mask'][idx] = False
        tid = info['task_id']
        uid = info['rollout_uid']

        # Set Reward
        self.agent.set_task_reward(uid, score, success)

        # Freeze the UID-level delivery/runtime trace before pop_training_data()
        # cleans the CMT and its transient symbolic registries.
        traj = state['trajectories'][idx]
        symbolic_trace = self.agent.get_symbolic_delivery_trace(uid, traj)

        # Extract Data
        training_sample = None
        if not is_eval:
            try:
                training_sample = self.agent.pop_training_data(uid)
            except Exception:
                pass # Already logged or handled inside agent
        step_count = sum(1 for msg in traj if isinstance(msg, dict) and msg.get('role') == 'assistant')
        task_obj = info.get("task_obj")
        task_metadata = (
            (task_obj.metadata or {}) if task_obj is not None else {}
        )
        is_synthetic = bool(
            str(tid).startswith("synth_")
            or task_metadata.get("is_synthetic")
            or task_metadata.get("source_task_id") is not None
        )
        state['final_results'][idx] = {
            "task_id": tid,
            "score": score,
            "success": success,
            "task_source": "synthetic" if is_synthetic else "original",
            "source_task_id": task_metadata.get("source_task_id"),
            "canonical_query_hash": task_metadata.get(
                "canonical_query_hash"
            ),
            "pool_version": task_metadata.get("pool_version"),
            "trajectory": state['trajectories'][idx],
            "training_sample": training_sample,
            "error": error,
            "rollout_uid":uid,
            "pseudo": False,
            "is_control": info.get('is_control', False),
            "candidate_ref": info.get('candidate_ref', None),
            "task_query": state.get('task_queries', [""] * len(state['final_results']))[idx], # Retrieve the corresponding query from state
            "step_count": step_count,
            "injected_experience_ids": (
                symbolic_trace["emitted"]["experience"]
                if symbolic_trace.get("context_mode") == "dynamic" else []
            ),
            "symbolic_delivery": symbolic_trace,
            "outcome_choice": outcome_choice,
        }

        # Immediate Resource Release (Optimization)
        # Delaying release until all 30 steps finish may leave many idle instances allocated
        if not is_timeout: # Timed-out instances are released together in cleanup_phase
            if state['instance_ids'][idx]:
                # self.thread_pool.submit(self.env_client.release_instance, state['instance_ids'][idx])
                self.env_manager.submit_release(state['instance_ids'][idx])
                state['instance_ids'][idx] = None
