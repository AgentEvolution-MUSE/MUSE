from abc import ABC, abstractmethod
import json
import threading
from pathlib import Path
from typing import List, Dict, Optional, Callable, Any, Union
from loguru import logger
from muse.agents import MUSEAgent
from muse.env_manager import MUSEEnvironmentManager
from muse.legacy.schema.task import Task
from muse.supervision_generator import SupervisionGenerationManager
from muse.legacy.context_manager.cmt_linear import Linear_CMT


class BaseRolloutManagerDeprecated(ABC):
    """
    Base rollout manager.
    Coordinate agent and EnvManager interaction, execute task batches, and collect trajectories and results.
    """
    def __init__(self, config: Dict, agent:MUSEAgent, env_manager:MUSEEnvironmentManager, supervision_generation_manager:SupervisionGenerationManager = None):
        self.config = config
        self._agent = agent

        ## Agent APIs
        self.agent_prepare_step_fn: Callable[[List[str]], List[str]] = agent.prepare_step
        self.agent_batch_env_inference_fn: Callable[[List[str], bool], List[str]] = agent.batch_env_inference
        self.agent_parse_step_fn: Callable[[List[str], List[str]], List[Dict]] = agent.parse_step
        self.agent_reset_fn: Callable[[str], None] = agent.reset
        self.agent_init_task_context_fn: Callable[[str, List[Dict], str, str, Task], None] = agent.init_task_context
        self.agent_feed_observation_fn: Callable[[List[str], List[Any]], None] = agent.feed_observation
        self.agent_get_cmt_fn: Callable[[str], Union[Linear_CMT, None]] = agent.get_cmt
        self.agent_inference_fn: Callable = agent.inference
        self.agent_batch_inference_fn: Callable = agent.batch_inference
        self.agent_cleanup_task_fn = agent.cleanup_task
        self.agent_set_task_reward_fn = agent.set_task_reward
        self.agent_pop_training_data_fn = agent.pop_training_data




        self.env_manager = env_manager
        self.logger = logger
        self._generate_supervision_manager = supervision_generation_manager
        # SupervisionGeneration API
        self.supervision_generation_llm_judge_single_fn:Callable = self._generate_supervision_manager.task_filter._llm_judge_single


        self.train_batch_size = self.config.get('training', {}).get('batch_size', 16)
        self.eval_batch_size = self.config.get('evaluation', {}).get('batch_size', 32)
        self.max_interaction_steps = self.config.get('env', {}).get('max_interaction_steps', 30)

    def _synthetic_task_reward(self, task_obj:Task, task_id: str):
        """
        Score synthetic tasks with an LLM against query/ground_truth, avoiding mismatched environment evaluate(task_id=source_task_id).
        Return (success: bool, score: float).
        """
        if not self._generate_supervision_manager or not getattr(self._generate_supervision_manager, 'task_filter', None):
            self.logger.warning(f"[Synthetic] No TaskFilter available for LLM judge, using score=0.0")
            return False, 0.0
        messages = []
        cmt = self.agent_get_cmt_fn(task_id)
        if cmt is not None and hasattr(cmt, 'to_role_content') and hasattr(cmt, 'full_context'):
            messages = cmt.to_role_content(cmt.full_context)
        md = (task_obj.metadata or {})
        gt_traj = md.get("gt_traj") or md.get("source_gt_traj")
        success, score = self.supervision_generation_llm_judge_single_fn(
            query=(task_obj.query or ""),
            ground_truth=(task_obj.ground_truth or ""),
            ground_truth_traj=gt_traj,
            messages=messages,
            inference_fn=self.agent_inference_fn,
        )
        return success, score

    @abstractmethod
    def run_rollout(self, task_infos: List[Dict], is_eval: bool = False, pbar=None) -> List[Dict]:
        """
        Core interface for executing rollouts.

        Args:
            task_infos: List[Dict], each containing 'task_id', 'task_obj', 'env_task_id', etc.
            is_eval: Whether evaluation mode is enabled (no PPO training samples are extracted).
            pbar: Optional tqdm progress bar.

        Returns:
            List[Dict]: Results containing score, success, trajectory, etc.
        """
        pass

class BaseRolloutManager(ABC):
    """
    Base rollout manager.
    Coordinate interaction between the agent and EnvManager.
    """
    def __init__(self, config: Dict, agent:MUSEAgent, env_manager:MUSEEnvironmentManager, supervision_generation_manager:SupervisionGenerationManager = None, run_dir: Optional[str] = None):
        self.config = config
        # [Core design: retain object references only]
        self.agent = agent
        self.env_manager = env_manager
        self.supervision_generation_manager = supervision_generation_manager
        self.run_dir = Path(run_dir) if run_dir else None
        self.synthetic_debug_dir = None
        self._debug_save_lock = threading.Lock() if hasattr(__import__('threading'), 'Lock') else None

        if self.run_dir is not None:
            self.synthetic_debug_dir = self.run_dir / "synthetic_judge_debug"
            self.synthetic_debug_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logger

        self.train_batch_size = self.config.get('training', {}).get('batch_size', 16)
        self.eval_batch_size = self.config.get('evaluation', {}).get('batch_size', 32)
        self.max_interaction_steps = self.config.get('env', {}).get('max_interaction_steps', 30)

    def _synthetic_task_reward(
        self,
        task_obj: Task,
        uid: str,
    ) -> tuple[bool, float, Optional[Dict[str, Any]]]:
        """Compute rewards for synthetic tasks."""
        if not self.supervision_generation_manager or not getattr(self.supervision_generation_manager, 'task_filter', None):
            self.logger.warning(f"[Synthetic] No TaskFilter available for LLM judge, using score=0.0")
            return False, 0.0, None

        messages = []
        # Call directly through the agent reference
        cmt = self.agent.get_cmt(uid)

        if cmt is None:
            self.logger.error(f"🔴 [CRITICAL DEBUG] Context LOST for {uid} during Reward Calculation!")
            return False, 0.0, None

        if cmt is not None and hasattr(cmt, 'to_role_content') and hasattr(cmt, 'full_context'):
            messages = cmt.to_role_content(cmt.full_context)

        if len(messages) <= 2:
            self.logger.warning(f"🟡 [DEBUG] Context too short for {uid}: {len(messages)} turns. Is Agent acting?")

        md = (task_obj.metadata or {})
        gt_traj = md.get("gt_traj") or md.get("source_gt_traj")

        task_filter = self.supervision_generation_manager.task_filter
        if task_filter._outcome_choice_enabled():
            result = task_filter._score_choice_single(
                query=(task_obj.query or ""),
                ground_truth=(task_obj.ground_truth or ""),
                ground_truth_traj=gt_traj,
                messages=messages,
                inference_fn=self.agent.inference,
            )
            if result is None:
                return False, 0.0, None
            return result.success, result.reward, result.diagnostics()

        success, score = task_filter._llm_judge_single(
            query=(task_obj.query or ""),
            ground_truth=(task_obj.ground_truth or ""),
            ground_truth_traj=gt_traj,
            messages=messages,
            inference_fn=self.agent.inference,
        )
        return success, score, None

    def _save_synthetic_judge_debug(
        self,
        task_info: Dict,
        task_obj: Task,
        gt_traj: Optional[List[Dict]],
        judge_chat_messages: Optional[List[Dict[str, str]]],
        judge_raw_text: Optional[str],
        final_reward: float,
        success: bool,
        trajectory: List[Dict],
        error_msg: Optional[str],
        cmt_messages: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        if self.synthetic_debug_dir is None:
            return

        safe_uid = str(task_info.get('rollout_uid', task_info.get('task_id', 'unknown'))).replace('/', '_').replace(' ', '_')
        out_file = self.synthetic_debug_dir / f"{safe_uid}.json"
        payload = {
            "task_id": task_info.get('task_id'),
            "rollout_uid": task_info.get('rollout_uid'),
            "rollout_id": task_info.get('rollout_id'),
            "task_query": task_obj.query if task_obj is not None else None,
            "ground_truth": task_obj.ground_truth if task_obj is not None else None,
            "gt_traj": gt_traj,
            "cmt_messages": cmt_messages,
            "judge_chat_messages": judge_chat_messages,
            "judge_raw_text": judge_raw_text,
            "final_reward": final_reward,
            "success": success,
            "error": error_msg,
            "trajectory": trajectory,
        }
        try:
            self.logger.info(f"Save synthetic judge debug data for {safe_uid} at {out_file}")
            with self._debug_save_lock:
                with open(out_file, 'w', encoding='utf-8') as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save synthetic judge debug data for {safe_uid}: {e}")

    @abstractmethod
    def run_rollout(self, task_infos: List[Dict], is_eval: bool = False, pbar=None) -> List[Dict]:
        pass
