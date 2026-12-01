from muse.paths import output_path
import copy
import time, random
import json, re, uuid

from typing import List, Dict, Any, Tuple, Optional, Set

from tqdm import tqdm

from muse.configuration import normalize_model_runtime_config
from muse.legacy.schema.task import Task
from muse.env_manager import MUSEEnvironmentManager
from muse.agents import load_agent
from muse.model_weight_trainer import load_model_weight_trainer
from muse.assembly import LazyComponents, requires_model_weight_trainer
from muse.plugins import load_plugins, registry
from muse.rollout_manager import load_rollout_manager
from muse.metacognitive_gating import load_metacognitive_gating_manager, MetacognitiveGatingManager
from muse.metacognitive_gating.observability import build_decision_record, decision_metrics
from muse.evolvers import (
    EvolutionRunContext,
    EvolverResources,
    EvolutionRolloutService,
    component_rollout_requirements,
)
from muse.utils.rollout_tracking import build_rollout_source_metrics
from muse.utils.terminal_style import log_semantic, progress_colour
from muse.experience.experience_policy import (
    collect_dynamic_experience_ids_by_tid,
    compute_task_delta_utility_signals,
)
from muse.functional_toolset.utility_policy import (
    TOOL_UTILITY_SCOPE_NONE,
    TOOL_UTILITY_SCOPE_TEST_DYNAMIC,
    is_tool_deployment_result,
    normalize_tool_utility_scope,
)
from muse.core.global_best_checkpoint import (
    ConvergenceTracker,
    EvaluationMetrics,
    GlobalBestCheckpoint,
    MetricDecision,
)
from muse.configuration import get_metacognitive_gating_config
from muse.core.artifact_writer import ArtifactWriter
from muse.core.run_log_capture import RunLogCapture
from muse.core.checkpoint_retention import prune_evolution_checkpoints
from muse.core.model_runtime_coordinator import ModelRuntimeCoordinator
from muse.core.record_paths import resolve_record_root
from muse.core.evaluation_selection import select_evaluation_tasks
from muse.general_principles.config import with_resolved_general_principles
from muse.tracker import load_tracker
from muse.symbolic_integration.static_verification import (
    build_closed_book_assets,
)
from muse.symbolic_integration.observability import summarize_symbolic_delivery
from muse.utils.debug_artifacts import (
    allocate_symbolic_delivery_artifact_name,
    write_evaluation_artifacts,
    write_symbolic_delivery_artifacts,
)
from muse.type_contracts import (
    EnvironmentManagerRef,
    MUSEAgentRef,
    RolloutManagerRef,
    SupervisionGenerationManagerRef,
    TrackerRef,
    TrainerRef,
)

from loguru import logger
from collections import defaultdict
import torch
import numpy as np

import hashlib
import gc
from pathlib import Path


def get_configured_agent_type(config: Dict) -> str:
    return config.get("agent", {}).get("agent_type", "base")


def should_request_supervision_refresh(
    decision: MetricDecision,
    active_model_path: Optional[str],
) -> bool:
    return bool(
        decision is MetricDecision.PROMOTE
        and active_model_path
    )


def _initialize_generate_supervision_manager(
    config,
    env_manager,
    env_type,
    manager_cls=None,
):
    try:
        if manager_cls is None:
            sg_cfg = config.get("supervision_generator") if isinstance(config, dict) else None
            sg_type = (sg_cfg or {}).get("type", "base") if isinstance(sg_cfg, dict) else "base"
            manager_cls = registry.resolve("supervision_generator", sg_type)
        manager = manager_cls(
            env_manager=env_manager,
            env_type=env_type,
            config=config,
        )
    except (ImportError, ModuleNotFoundError) as error:
        return None, error
    return manager, None


def str_to_data_id(task_id: str) -> int:
    """
    Convert an arbitrary string task_id into a unique int64 data_id.
    For GRPO grouping, keep task IDs consistent across batches and machines.

    Method: SHA256 -> first 15 hexadecimal digits -> integer -> within int64 range.
    """
    # 1. Encode and compute SHA256.
    hash_object = hashlib.sha256(task_id.encode('utf-8'))
    hex_dig = hash_object.hexdigest()

    # 2. Take the first 15 hexadecimal characters (15 * 4 = 60 bits).
    # This fits in torch.long (int64) without overflow.
    subset = hex_dig[:15] # Take 15 hexadecimal digits to keep the value positive and within signed int64.

    return int(subset, 16)


class MUSEEvolutionEngine:
    def __init__(self, config: Dict):
        self.config: Dict[str, Dict] = with_resolved_general_principles(
            normalize_model_runtime_config(config)
        )
        from muse.validation import validate_muse_config
        validate_muse_config(self.config)
        self.recipe = registry.resolve("recipe", self.config.get("engine", {}).get("recipe", "muse"))()
        self.logger = logger
        self.server_process = None
        self.server_port = self.config.get("env", {}).get("port", 8080)

        # A timestamp with second-level precision is not unique enough for
        # parallel experiments: two jobs launched in the same second used to
        # share DebugEvalRecord and checkpoint/rolling_buffer directories.
        # Append an independent random watermark so every process owns its
        # artifacts even when configs start simultaneously.
        run_watermark = uuid.uuid4().hex[:8]
        self.run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{run_watermark}"

        root_dir = resolve_record_root(self.config)
        self.run_dir = root_dir / f"{self.run_id}_MUSE"
        # Never silently attach a new run to an existing artifact directory.
        # A UUID collision is extremely unlikely, but failing here is safer than
        # allowing two trainers to overwrite each other's reward dumps.
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.run_log_capture: RunLogCapture | None = None
        if bool(self.config.get("engine", {}).get("save_run_log", True)):
            self.run_log_capture = RunLogCapture(self.run_dir / "run.log")
            self.run_log_capture.start()
        self.artifact_writer = ArtifactWriter(
            max_pending=int(
                self.config.get("engine", {}).get("artifact_queue_size", 128)
            )
        )
        self.logger.info(f"Records would be saved at {self.run_dir}")

        self.env_max_workers = self.config['env'].get('max_workers', 16)
        self.train_batch_size = self.config['training'].get('batch_size', 16)
        self.eval_batch_size = self.config['evaluation'].get('batch_size', 32)
        self.env_type = self.config['env'].get('type', 'appworld')

        self.tracker: TrackerRef = load_tracker(self.config)
        project = self.config.get("tracker", {}).get("project", "MUSE-Self-Evolution")
        workspace = self.config.get("tracker", {}).get("workspace", "")
        experiment_name = "_".join([self.config.get("tracker", {}).get("exp_name", ""), str(self.run_id)])
        try:
            self.tracker.init(
                project=project,
                workspace=workspace,
                experiment_name=experiment_name,
                config=self.config, # Automatically record hyperparameters for the entire experiment.
            )
        except:
            pass

        self.env_manager: EnvironmentManagerRef = MUSEEnvironmentManager(config)
        self.env_client = self.env_manager.env_client

        self._init_task_lists()

        available_gpus = torch.cuda.device_count()
        tp_size = self.config['agent'].get('tensor_parallel_size', available_gpus)

        self.logger.info(f"Initializing model parameter via vLLM with tensor_parallel_size={tp_size} (Visible GPUs: {available_gpus})")


        self.logger.info(f"Loading MUSE Agent")

        # =====================================================================
        # [Core assembly] Load the Agent dynamically.
        # =====================================================================
        agent_type = get_configured_agent_type(self.config)
        self.logger.info(f"loading {agent_type} agent")
        self.agent: MUSEAgentRef = load_agent(self.config, agent_type)


        self.data_collator = None
        self.trainer = None
        if requires_model_weight_trainer(self.config):
            from muse.model_weight_trainer import MUSEDataCollator
            self.data_collator = MUSEDataCollator(self.config, self.agent.tokenizer)
            self.trainer = load_model_weight_trainer(
                self.config, agent=self.agent, run_dir=self.run_dir,
                type=self.config.get("training", {}).get("type", "base"),
                tracker=self.tracker,
            )

        # Supervision Generation: synthesize training tasks, with conditional imports preserving existing dependencies.
        self.supervision_generation_manager: (
            SupervisionGenerationManagerRef | None
        ) = None
        sg_cfg = self.config.get("supervision_generator")
        if isinstance(sg_cfg, dict) and sg_cfg.get("enabled", False):
            self.supervision_generation_manager, supervision_generation_import_error = (
                _initialize_generate_supervision_manager(
                    config=self.config,
                    env_manager=self.env_manager,
                    env_type=self.env_type,
                )
            )
            if supervision_generation_import_error is None:
                configure_retirement = getattr(
                    self.supervision_generation_manager,
                    "configure_retirement_state",
                    None,
                )
                if callable(configure_retirement):
                    configure_retirement(self.run_dir / "supervision_generation")
                self.logger.info(f"[Engine] Supervision Generation module initialized.")
            else:
                raise ImportError(
                    "supervision_generator.enabled=True but its dependencies failed to load"
                ) from supervision_generation_import_error


        # =====================================================================
        # [Core assembly] Load the Rollout Manager dynamically.
        # =====================================================================
        rm_type = self.config.get('engine', {}).get('rollout_manager', 'sync')
        self.logger.info(f"Loading Rollout Manager: [{rm_type.upper()}] Mode")
        self.rollout_manager: RolloutManagerRef = load_rollout_manager(
            config=self.config,
            agent=self.agent,
            env_manager=self.env_manager,
            supervision_generation_manager=self.supervision_generation_manager,
            type=rm_type,
            run_dir=str(self.run_dir),
        )
        self.model_runtime = ModelRuntimeCoordinator(
            config=self.config,
            agent=self.agent,
            trainer=self.trainer,
            rollout_manager=self.rollout_manager,
            logger=self.logger,
        )
        self.model_runtime.initialize()
        if rm_type == "async" and self.supervision_generation_manager is not None:
            explorer = getattr(self.supervision_generation_manager, "explorer", None)
            if explorer is not None:
                self.rollout_manager.configure_supervision_explorer(explorer)

        if self.agent.general_principle_manager:
            self.agent.general_principle_manager.agent_async_inference_fn = self.agent.async_inference
            self.agent.general_principle_manager.agent_async_batch_inference_fn = self.agent.async_batch_inference
        toolset_manager = self.agent.functional_toolset_manager
        if toolset_manager:
            toolset_manager.agent_async_inference_fn = self.agent.async_inference
            if getattr(toolset_manager, "generator", None) is not None:
                toolset_manager.generator.agent_async_inference_fn = self.agent.async_inference

        # =====================================================================
        # [Core assembly] Load the MetacognitiveGating Manager.
        # =====================================================================
        self.metacognitive_gating_manager: MetacognitiveGatingManager = load_metacognitive_gating_manager(self.config, self.agent)
        random_schedule = getattr(self.metacognitive_gating_manager, "random_schedule", None)
        if random_schedule is not None:
            # Commit the entire plan before baseline evaluation or evolution.
            schedule_path = self.run_dir / "metacognitive" / "random_schedule.json"
            self.artifact_writer.submit_json(schedule_path, random_schedule.record())
            self.artifact_writer.flush()
            self.logger.info(f"[RandomRouting] Fixed plan saved at {schedule_path}")
        evolution_rollout_service = EvolutionRolloutService(
            config=self.config,
            rollout_manager=self.rollout_manager,
            eval_batch_size=self.eval_batch_size,
            env_type=self.env_type,
            logger=self.logger,
        )
        evolver_resources = EvolverResources(
            agent=self.agent,
            config=self.config,
            run_dir=self.run_dir,
            logger=self.logger,
            rollout_service=evolution_rollout_service,
            artifact_writer=self.artifact_writer,
        )
        selected = self.config.get("engine", {}).get("evolvers", {})
        if not isinstance(selected, dict):
            raise ValueError("engine.evolvers must map component slots to registered names")
        unknown = set(selected) - {"experience", "principle", "toolset", "model_weight"}
        if unknown:
            raise ValueError(f"Unknown MUSE evolver slots: {sorted(unknown)}")
        self.components = LazyComponents({
            slot: (lambda slot=slot: registry.resolve("evolver", selected.get(slot, slot))(evolver_resources))
            for slot in ("experience", "principle", "toolset")
        })
        self.components.factories["model_weight"] = lambda: self._build_model_weight_evolver(selected)
        # Capture the resolved settings before any evolution mutates model paths.
        self.artifact_writer.submit_json(self.run_dir / "resolved_config.json", self.config)
        import yaml
        serializable_config = json.loads(json.dumps(self.config, default=str))
        self.artifact_writer.submit_text(
            self.run_dir / "resolved_config.yaml",
            yaml.safe_dump(serializable_config, sort_keys=False, allow_unicode=True),
        )
        self.artifact_writer.flush()

        self.iteration = 0
        self.evolve_iteration = 0 # Number of evolution rounds.
        self.task_cursor = 0
        self.last_evolve_iteration = 0

        # self.window_size = self.config["metacognitive_trigger"].get("window_size", 32)
        # self.pseudo_init_size = self.config["metacognitive_trigger"].get("pseudo_init_size", self.window_size)
        # self.window_history: List[Dict] = [{'success': True, 'pseudo': True}] * self.pseudo_init_size
        # self.window_threshod = self.config['metacognitive_trigger'].get('threshold', 0.5)


    @property
    def experience_evolver(self):
        return self.components["experience"]

    @property
    def principle_evolver(self):
        return self.components["principle"]

    @property
    def toolset_evolver(self):
        return self.components["toolset"]

    @property
    def model_weight_evolver(self):
        return self.components["model_weight"]

    def _build_model_weight_evolver(self, selected):
        if self.trainer is None:
            raise ValueError("Model-weight evolution requires engine.evolve_model=true")
        from muse.evolvers.model_weight_evolver import ModelWeightEvolverResources
        resources = ModelWeightEvolverResources(
            agent=self.agent, config=self.config, run_id=self.run_id,
            logger=self.logger, trainer=self.trainer, data_collator=self.data_collator,
            tracker=self.tracker, model_runtime=self.model_runtime,
        )
        return registry.resolve("evolver", selected.get("model_weight", "model_weight"))(resources)

    def _init_task_lists(self):
        from muse.core.oracle_supervision import select_oracle_supervision

        self.logger.info(f"Initializing tasks from scratch...")
        all_training_ids = self.env_manager.get_env_profile(
            split=self.config['training'].get("split", "train")
        )
        selection = select_oracle_supervision(all_training_ids, self.config)
        self.all_training_task_ids = selection.all_task_ids
        self.training_task_ids = selection.oracle_task_ids
        self.supervision_source_task_ids = selection.exploration_task_ids
        self.train_tasks = [Task(task_id=tid, env_type=self.env_type) for tid in self.training_task_ids]

        self.test_task_ids = tuple(self.env_manager.get_env_profile(split=self.config['evaluation'].get("split", "test_normal")))
        self.test_tasks = [Task(task_id=tid, env_type=self.env_type) for tid in self.test_task_ids]

        if "oracle_supervision" in self.config['training']:
            if set(self.all_training_task_ids) & set(self.test_task_ids):
                raise ValueError("Limited Oracle experiment requires disjoint training and evaluation tasks")
            record = selection.record()
            record["training_split"] = self.config['training'].get("split", "train")
            record["evaluation_split"] = self.config['evaluation'].get("split", "test_normal")
            record["evaluation_task_count"] = len(self.test_tasks)
            self.artifact_writer.submit_json(self.run_dir / "oracle_supervision.json", record)
            self.artifact_writer.flush()
            self.logger.info(
                f"[OracleBudget] selected={len(self.train_tasks)}/{len(self.all_training_task_ids)} "
                f"requested={selection.fraction:.1%} seed={selection.seed} "
                f"exploration={len(self.supervision_source_task_ids)} scope={selection.exploration_scope}"
            )
            self.tracker.log({
                "Oracle/Task_Count": len(self.train_tasks),
                "Oracle/Actual_Fraction": record["actual_fraction"],
                "Oracle/Exploration_Environment_Count": len(self.supervision_source_task_ids),
            })

        if not self.train_tasks:
            self.logger.warning(
                f"[Tasks] train_tasks is empty. Check: 1) Env service is running (env.port), "
                "2) get_env_profile(split='train') returns non-empty list."
            )
        if not self.test_tasks:
            self.logger.warning(
                f"[Tasks] test_tasks is empty. Check get_env_profile(split='test_normal')."
            )

    # =========================================================================
    #                               Rollout Interfaces
    # =========================================================================

    def _get_next_batch_task_infos(self, batch_size) -> List[Dict]:
        """
        [Helper] Fetch the next test-set batch and package it as task_infos.
        """
        source_tasks = self.test_tasks # List[Task]
        total_tasks = len(source_tasks)

        start = self.task_cursor
        end = start + batch_size

        if end <= total_tasks:
            batch_objs = source_tasks[start:end]
            self.task_cursor = end
        else:
            self.logger.info(f">>> Test Set Epoch Finished! Wrapping around...")
            remaining = source_tasks[start:]
            diff = batch_size - len(remaining)
            batch_objs = remaining + source_tasks[:diff]
            self.task_cursor = diff

        # Package task_infos (synthetic tasks create environments with source_task_id).
        batch_infos = []
        for i, task in enumerate(batch_objs):
            env_task_id = (task.metadata or {}).get("source_task_id", task.task_id)
            rollout_uid = f"{task.task_id}_deployment_run_{uuid.uuid4().hex[:6]}"
            batch_infos.append({
                'task_id': task.task_id,
                'task_obj': task,
                'env_task_id': env_task_id,
                'data_id': str_to_data_id(task.task_id), # data_id is unimportant here.
                'rollout_id': 0,
                'rollout_uid': rollout_uid
            })
        return batch_infos



    def evaluate_tasks(
        self,
        task_ids: List[str] = None,
        task_infos: List[Dict] = None,
        task_pool: Optional[List[Task]] = None,
        is_eval: bool = True,
        temperature: Optional[float] = None,
        frequency_scope: Optional[str] = None,
        tool_utility_scope: str = TOOL_UTILITY_SCOPE_NONE,
    ) -> List[Dict]:
        """
        Targeted Evaluation for specific tasks.
        [Updated] Adapted for new _step_wise_batch_rollout API (List[Dict]).
        task_pool: Optional pool for resolving task_obj during evolution validation with synthetic tasks.
        """
        tool_utility_scope = normalize_tool_utility_scope(tool_utility_scope)
        if not task_ids and not task_infos:
            return []

        # 1. Build an ID-to-Task lookup, with a mixed pool when synthetic tasks are present.
        if not task_ids:
            task_ids = [info.get('task_id') for info in task_infos]
        elif not task_infos:
            if task_pool is not None:
                all_tasks_source = task_pool
            else:
                all_tasks_source = self.train_tasks + self.test_tasks
            task_map = {t.task_id: t for t in all_tasks_source}

            # 2. Package in task_infos format.
            task_infos = []
            for i, tid in enumerate(task_ids):
                # Look up the Task object, or create a basic one if absent (e.g. a manually specified temporary ID).
                # Ensure the Task class is imported.
                task_obj = task_map.get(tid)
                if task_obj is None:
                    # Fallback: create a temporary object.
                    task_obj = Task(task_id=tid, env_type=self.env_type)
                env_task_id = (task_obj.metadata or {}).get("source_task_id", tid)
                rollout_uid = f"{tid}_eval_{uuid.uuid4().hex[:6]}"
                task_infos.append({
                    'task_id': tid,
                    'task_obj': task_obj, # Pass the Task object.
                    'env_task_id': env_task_id,
                    'data_id': str_to_data_id(tid),
                    'rollout_id': 0,        # Evaluation runs once by default.
                    'rollout_uid': rollout_uid
                })
        else:
            raise ValueError("not task_ids or not task_infos")

        self.logger.info(f"Starting Targeted Evaluation for {len(task_ids)} tasks...")

        rm_type = self.config.get('engine', {}).get('rollout_manager', 'sync')
        all_results = []
        with tqdm(total=len(task_infos), desc="Evaluation", unit="traj", position=0, leave=True, colour=progress_colour("evaluation")) as pbar:
            if rm_type == "async":
                all_results = self.rollout_manager.run_rollout(task_infos, is_eval=is_eval, pbar=pbar, temperature=temperature)
            else:
                chunk_size = self.eval_batch_size
                for i in range(0, len(task_infos), chunk_size):
                    chunk = task_infos[i:i+chunk_size]
                    results = self.rollout_manager.run_rollout(chunk, is_eval=is_eval, pbar=pbar, temperature=temperature)
                    all_results.extend(results)

        # Count only actually emitted dynamic Memories. Static A/B results carry
        # context_mode=static and are excluded even if they contain asset IDs.
        if hasattr(self.agent, "experience_manager") and self.agent.experience_manager:
            scope = frequency_scope or (
                "test_dynamic" if is_eval else "training_dynamic"
            )
            grouped_results = defaultdict(list)
            for result in all_results:
                if isinstance(result, dict) and result.get("task_id") is not None:
                    grouped_results[str(result["task_id"])].append(result)
            emitted_by_tid = collect_dynamic_experience_ids_by_tid(grouped_results)
            updated_count = self.agent.experience_manager.record_dynamic_retrievals(
                emitted_by_tid,
                scope=scope,
            )
            has_dynamic_result = any(
                (
                    (result.get("symbolic_delivery") or {}).get("context_mode")
                    == "dynamic"
                )
                for result in all_results
                if isinstance(result, dict)
            )
            if has_dynamic_result:
                self._write_experience_frequency_record(
                    phase="test" if is_eval else "training",
                    emitted_by_tid=emitted_by_tid,
                )
            if is_eval and updated_count > 0:
                self.agent.experience_manager.save(self.run_dir / 'experience_bank')

        if hasattr(self.agent, "functional_toolset_manager") and self.agent.functional_toolset_manager:
            manager = self.agent.functional_toolset_manager
            deployment_results = [
                result
                for result in all_results
                if isinstance(result, dict)
                and result.get("task_id") is not None
                and is_tool_deployment_result(result, tool_utility_scope)
            ]
            if deployment_results:
                results_by_tid = defaultdict(list)
                for result in deployment_results:
                    results_by_tid[str(result["task_id"])].append(result)

                current_task_scores = {
                    task_id: sum(
                        float(result.get("score", 0.0) or 0.0)
                        for result in results
                    ) / len(results)
                    for task_id, results in results_by_tid.items()
                    if results
                }
                signal_result = compute_task_delta_utility_signals(
                    current_task_scores,
                    manager.previous_test_task_scores,
                )
                used_tools_by_tid = defaultdict(set)
                runtime_trajectory_count = 0

                for result in deployment_results:
                    trajectory = result.get("trajectory") or []
                    if not trajectory:
                        continue
                    symbolic_delivery = result.get("symbolic_delivery") or {}
                    executed_tools = set(
                        (symbolic_delivery.get("executed") or {}).get(
                            "tool", []
                        )
                    )
                    used_tools = manager.record_tool_runtime_from_trajectory(
                        trajectory,
                        result.get("score", 0.0),
                        allowed_tool_names=executed_tools,
                    )
                    if not used_tools:
                        continue
                    runtime_trajectory_count += 1
                    used_tools_by_tid[str(result["task_id"])].update(used_tools)

                utility_update_count = 0
                for task_id, used_tools in used_tools_by_tid.items():
                    unique_tools = sorted(used_tools)
                    manager.record_tool_task_exposure(unique_tools)
                    if task_id in signal_result.signals:
                        utility_update_count += manager.update_tool_scores_from_signal(
                            unique_tools,
                            signal_result.signals[task_id],
                        )

                manager.previous_test_task_scores.update(current_task_scores)
                self.logger.info(
                    f'[ToolUtility][test_dynamic] tasks={len(current_task_scores)} called_tasks={len(used_tools_by_tid)} runtime_trajectories={runtime_trajectory_count} score_updates={utility_update_count} global_delta={signal_result.global_delta:.4f} insufficient_history={signal_result.insufficient_history}',
                )
                manager.save_toolset(self.run_dir / "tools" / "toolset.json")

        return all_results

    def _restart_environment_at_phase_boundary(self, phase_name: str) -> bool:
        """Restart through the component that owns the active environment adapter."""
        restart = getattr(
            self.rollout_manager,
            "restart_environment_at_phase_boundary",
            None,
        )
        if not callable(restart):
            restart = self.env_manager.restart_at_phase_boundary
        success = bool(restart(phase_name))
        if not success:
            raise RuntimeError(
                f"environment restart failed after phase {phase_name}"
            )
        return True

    def run_full_evaluation(
        self,
        evolved: Optional[bool] = None,
        stage_label: str = None,
        *,
        evoloved: Optional[bool] = None,
    ):
        """Evaluate the entire validation set in chunks."""
        if evolved is not None and evoloved is not None:
            raise TypeError("Specify either 'evolved' or legacy alias 'evoloved', not both")
        is_evolved = bool(evoloved) if evolved is None and evoloved is not None else bool(evolved)
        self.artifact_writer.flush()
        prefix = f"Evaluation after {self.evolve_iteration} Evolution steps" if is_evolved else \
            f"Evaluation after {self.iteration} deployment iterations"
        if stage_label:
            prefix = f"{prefix} [{stage_label}]"

        banner = "#" * 60
        self.logger.info(f"\n{banner}\n###  🚀 STARTING FULL EVALUATION: {prefix}  ###\n{banner}")

        if not self.test_tasks:
            self.logger.warning(f"[Evaluation] No test tasks available. Skipping evaluation.")
            return {}, 0.0, 999.0, 999.0, 0.0

        evaluation_tasks = select_evaluation_tasks(
            self.test_tasks,
            self.config.get("evaluation", {}).get("max_tasks"),
        )
        task_ids = [t.task_id for t in evaluation_tasks]
        self.env_manager.begin_rollout_phase(len(task_ids), "full_test")
        try:
            all_results = self._evaluate_full_test_with_recovery(
                task_ids=task_ids,
                evaluation_tasks=evaluation_tasks,
            )
        finally:
            # Also clean up when rollout generation raises: otherwise stale
            # counters/processes leak into the next evolution phase.
            self._restart_environment_at_phase_boundary("full_test")

        failed_results = [
            result
            for result in all_results
            if isinstance(result, dict) and result.get("error")
        ]
        if failed_results:
            failure_counts = defaultdict(int)
            for result in failed_results:
                failure_counts[str(result.get("error"))] += 1
            self.logger.warning(
                f'[Evaluation] {len(failed_results)} of {len(all_results)} rollouts failed: {dict(failure_counts)}',
            )
            for result in failed_results[:5]:
                self.logger.warning(
                    f"[Evaluation failure] task_id={result.get('task_id')} rollout_uid={result.get('rollout_uid')} steps={result.get('step_count', 0)} error={result.get('error')}",
                )
        runtime_trajectory_count = sum(
            1
            for result in all_results
            if isinstance(result, dict) and result.get("trajectory")
        )
        if all_results and runtime_trajectory_count == 0:
            self.logger.warning(
                f'[Evaluation] No runtime trajectories were produced for {len(all_results)} results; inspect the failure summary above.',
            )
        avg_metrics = (sum([float(result["score"] >= 1.0) for result in all_results]) / len(all_results)) if all_results else 0.0
        mean_score = (
            sum(float(result.get("score", 0.0)) for result in all_results)
            / len(all_results)
            if all_results
            else 0.0
        )

        # Compute the average step count of successful trajectories.
        successful_results = [r for r in all_results if r.get("score", 0.0) >= 1.0]
        avg_success_steps = sum(r.get("step_count", 0) for r in successful_results) / len(successful_results) if successful_results else 999
        avg_steps = sum(r.get("step_count", 0) for r in all_results) / len(all_results) if all_results else 999

        if stage_label:
            normalized_stage = re.sub(r"[^a-zA-Z0-9_-]+", "_", stage_label.strip()).strip("_") or "stage"
            save_name = f"evaluate_at_iteration_{self.evolve_iteration}_{normalized_stage}.json"
        else:
            save_name = f"evaluate_at_iteration_{self.evolve_iteration}.json"
        savePath = write_evaluation_artifacts(
            self.run_dir,
            save_name,
            all_results,
            artifact_writer=self.artifact_writer,
        )
        symbolic_summary = summarize_symbolic_delivery(all_results)
        write_symbolic_delivery_artifacts(
            self.run_dir,
            "test",
            save_name,
            all_results,
            summary=symbolic_summary,
            artifact_writer=self.artifact_writer,
        )
        self.logger.info(
            f'[Symbolic delivery summary][test] {symbolic_summary}',
        )

        log_semantic(
            self.logger,
            "report",
            f"Full Evaluation Complete. Avg success rate: "
            f"{avg_metrics * 100:.2f}% | Mean score: {mean_score:.4f} | "
            f"Avg Steps (Success only): {avg_success_steps:.2f} | "
            f"Avg Steps: {avg_steps:.2f}",
            report=True,
        )
        gc.collect()

        if hasattr(self.agent, "experience_manager") and self.agent.experience_manager:
            self.agent.experience_manager.save(self.run_dir / 'experience_bank')
        try:
            # Keep the paper curve to one baseline/candidate point per round.
            # A restored hybrid is a different evaluated state, not another
            # candidate at the same Evolution iteration.
            metric_prefix = (
                "Middle/Post_Restore_Test"
                if stage_label == "deployed_after_restore"
                else "Middle/Test_Eval"
            )
            log_dict = {
                f"{metric_prefix}_SR": avg_metrics,
                f"{metric_prefix}_Mean_Score": mean_score,
                f"{metric_prefix}_Avg_Success_Step": avg_success_steps,
                f"{metric_prefix}_Avg_Step": avg_steps,
                "Outer/Evolve_Iteration": getattr(self, "evolve_iteration", 0),
                "Outer/Deployment_Iteration": getattr(self, "iteration", 0)
            }
            self.tracker.log(log_dict)
        except:
            pass

        return all_results, avg_metrics, avg_steps, avg_success_steps, mean_score

    def _evaluate_full_test_with_recovery(
        self,
        *,
        task_ids: List[str],
        evaluation_tasks: List[Task],
    ) -> List[Dict[str, Any]]:
        """Aggregate once after the rollout manager has recovered missing results."""
        return self.evaluate_tasks(
            task_ids=task_ids,
            task_pool=evaluation_tasks,
            tool_utility_scope=TOOL_UTILITY_SCOPE_TEST_DYNAMIC,
        )

    def run_training_set_exploration(
        self,
        max_sampled_task_num: int = 32,
        n_samples_per_task: int = 8,
        task_pool: Optional[List[Task]] = None,
        apply_symbolic_provenance_filter: bool = False,
    ) -> Dict[str, List[Dict]]:
        """
        Sample exploratory rollouts on the training set, supporting Sync and Async scheduling automatically.
        Run n_samples_per_task rollouts for each selected task.

        Args:
            max_sampled_task_num: Number of distinct training task IDs to sample.
            n_samples_per_task: Repeated samples per task (default 4, for diversity).
            task_pool: Optional pool to sample from, including mixed synthetic tasks such as Supervision Generation.

        Returns:
            Dict[str, List[Dict]]:
                Key: task_id
                Value: List of result dicts [{'trajectory':..., 'score':...}, ...]
            rollout_results: Dict[str, List[Dict]], {tid:[ResultDict, ...]}, where ResultDict contains:
            {
                "task_id": tid,
                "score": score,
                "success": success,
                "trajectory": trajectories,
                "training_sample": training_sample,
                "error": error,
                "pseudo": False
            }
        """
        # self.env_manager.reinit_resources(restart_server=False)

        all_tasks = task_pool if task_pool is not None else self.train_tasks
        from muse.core.oracle_supervision import training_task_budget

        max_sampled_task_num = training_task_budget(
            self.config, len(all_tasks), max_sampled_task_num
        )

        grouped_tasks = defaultdict(list)
        for task in all_tasks:
            env_id = (task.metadata or {}).get("source_task_id", task.task_id)
            grouped_tasks[env_id].append(task)

        available_env_ids = list(grouped_tasks.keys())
        random.shuffle(available_env_ids)

        sampled_tasks:List[Task] = []
        selected_env_ids = []
        max_sampled_task_num = max(0, max_sampled_task_num)

        # Each env_id may contain multiple task variants, especially when synthetic
        # or self-supervision_generation tasks are mixed in. We shuffle inside each env cluster
        # once, then sample by index across clusters below. This avoids taking all
        # variants from one env_id before giving other env_ids a chance.
        shuffled_grouped_tasks = {}
        max_tasks_per_env = 0
        for env_id in available_env_ids:
            env_tasks = list(grouped_tasks[env_id])
            random.shuffle(env_tasks)
            shuffled_grouped_tasks[env_id] = env_tasks
            max_tasks_per_env = max(max_tasks_per_env, len(env_tasks))

        # Round-robin over env clusters to prioritize env_id diversity:
        #   pass 0: take at most one task from every env_id
        #   pass 1: take a second task from env_ids that still have one
        #   ...
        # Therefore, when max_sampled_task_num <= number of env_ids, the sampled
        # tasks come from distinct env_ids. Repeated env_ids only appear after all
        # available env_ids have already contributed one task.
        for task_idx in range(max_tasks_per_env):
            for env_id in available_env_ids:
                if len(sampled_tasks) >= max_sampled_task_num:
                    break
                env_tasks = shuffled_grouped_tasks[env_id]
                if task_idx >= len(env_tasks):
                    continue
                # Count an env cluster once, even if later passes add more tasks
                # from the same env_id.
                if task_idx == 0:
                    selected_env_ids.append(env_id)
                sampled_tasks.append(env_tasks[task_idx])
            if len(sampled_tasks) >= max_sampled_task_num:
                break

        total_unique_tasks = len(sampled_tasks)
        total_rollouts = total_unique_tasks * n_samples_per_task

        self.logger.info(
            f"Starting Training Set Rollout: {len(selected_env_ids)} Env Clusters -> "
            f"{total_unique_tasks}/{max_sampled_task_num} tasks x {n_samples_per_task} samples = {total_rollouts} rollouts"
        )

        task_to_data_id = {t.task_id: str_to_data_id(t.task_id) for t in sampled_tasks}
        all_task_infos = []

        if apply_symbolic_provenance_filter:
            from muse.symbolic_integration.provenance import (
                SymbolicProvenancePolicy,
            )

        for sample_idx in range(n_samples_per_task):
            random.shuffle(sampled_tasks)
            for task in sampled_tasks:
                env_task_id = (task.metadata or {}).get("source_task_id", task.task_id)
                rollout_uid = f"{task.task_id}_rollout_{sample_idx}_{uuid.uuid4().hex[:6]}"
                task_info = {
                    'task_id': task.task_id,
                    'rollout_uid': rollout_uid,
                    'task_obj': task,
                    'env_task_id': env_task_id,
                    'data_id': task_to_data_id[task.task_id],
                    'rollout_id': str(sample_idx),
                    'context_mode': 'dynamic',
                    'static_assets': None
                }
                if apply_symbolic_provenance_filter:
                    task_info["symbolic_provenance_policy"] = (
                        SymbolicProvenancePolicy.for_trainer_task(
                            task.task_id,
                            task.metadata or {},
                            int(self.evolve_iteration),
                        )
                    )
                all_task_infos.append(task_info)

        random.shuffle(all_task_infos) # Shuffle globally.
        all_results = []
        rm_type = self.config.get('engine', {}).get('rollout_manager', 'sync')
        self.env_manager.begin_rollout_phase(total_rollouts, "training_rollout")

        try:
            with tqdm(total=total_rollouts, desc="Training Set Rollout", unit="traj", position=0, leave=True, colour=progress_colour("training_set")) as pbar:
                if rm_type == "async":
                    # Async mode: submit all tasks together.
                    all_results = self.rollout_manager.run_rollout(all_task_infos, is_eval=False, pbar=pbar)
                else:
                    # Sync mode: greedy conflict-free batching.
                    # Core change: conflict-free greedy first-fit batching.
                    # Split sampled_tasks into batch_size chunks with unique env_task_id values within each chunk.
                    batches:List[List] = []
                    batch_env_ids:List[Set] = [] # Quick lookup of env_id values already in each batch.
                    batch_size = self.train_batch_size
                    for info in all_task_infos:
                        env_id = info['env_task_id']
                        placed = False
                        for i in range(len(batches)):
                            if len(batches[i]) < batch_size and env_id not in batch_env_ids[i]:
                                batches[i].append(info)
                                batch_env_ids[i].add(env_id)
                                placed = True
                                break
                        if not placed:
                            batches.append([info])
                            batch_env_ids.append({env_id})

                    for batch_infos in batches:
                        batch_results = self.rollout_manager.run_rollout(batch_infos, is_eval=False, pbar=pbar)
                        all_results.extend(batch_results)
                        gc.collect()
        finally:
            # Restart exactly once after the complete training rollout, not
            # once per async call/sync batch.  The helper also resets count=0.
            self._restart_environment_at_phase_boundary("training_rollout")

        # Aggregate statistics.
        aggregated_results: Dict[str, List[Dict]] = defaultdict(list)
        total_success, total_count = 0, 0
        task_id_to_scores = defaultdict(list)

        for res in all_results:
            tid = res['task_id']
            aggregated_results[tid].append(res)
            total_count += 1
            if res['success']: total_success += 1
            task_id_to_scores[tid].append(res.get('score', 0.0))

        self.logger.info(f"=== Training Rollout Statistics ===")
        for tid, scores in task_id_to_scores.items():
            scores_np = np.array(scores)
            self.logger.info(f"Task: {tid} | Mean: {np.mean(scores_np):.4f} | Std: {np.std(scores_np):.4f} | Max: {np.max(scores_np):.4f} | Samples: {len(scores)}")

        success_rate = (total_success / total_count) if total_count > 0 else 0.0
        log_semantic(self.logger, "report", f"Global Stream Completed. Success Rate: {total_success}/{total_count} ({success_rate:.2%})", report=True)
        if (
            hasattr(self.agent, "experience_manager")
            and self.agent.experience_manager
        ):
            emitted_by_tid = collect_dynamic_experience_ids_by_tid(
                aggregated_results
            )
            raw_emitted_by_tid = collect_dynamic_experience_ids_by_tid(
                aggregated_results,
                deduplicate=False,
            )
            updated_retrievals = self.agent.experience_manager.record_dynamic_retrievals(
                emitted_by_tid,
                scope="training_dynamic",
                raw_emitted_by_tid=raw_emitted_by_tid,
            )
            if updated_retrievals:
                self.logger.info(
                    f'[Experience frequency][training] tids={len(emitted_by_tid)} logical_emissions={updated_retrievals}',
                )
            self._write_experience_frequency_record(
                phase="training",
                emitted_by_tid=emitted_by_tid,
            )
            self._update_experience_utility_from_rollouts(
                dict(aggregated_results),
                phase_label="training",
            )
        symbolic_summary = summarize_symbolic_delivery(all_results)
        evolve_iteration = int(getattr(self, "evolve_iteration", 0))
        symbolic_save_name, training_rollout_index = (
            allocate_symbolic_delivery_artifact_name(
                self.run_dir,
                phase="training",
                iteration=evolve_iteration,
                artifact_writer=self.artifact_writer,
            )
        )
        symbolic_summary.update({
            "evolve_iteration": evolve_iteration,
            "training_rollout_index": training_rollout_index,
            "rollout_count": total_count,
        })
        write_symbolic_delivery_artifacts(
            self.run_dir,
            "training",
            symbolic_save_name,
            all_results,
            summary=symbolic_summary,
            artifact_writer=self.artifact_writer,
        )
        self.logger.info(
            f'[Symbolic delivery summary][training] {symbolic_summary}',
        )

        try:
            source_metrics = build_rollout_source_metrics(all_results, sampled_tasks)
            self.tracker.log({
                "Middle/Train_Rollout_SR": success_rate,
                "Middle/Train_Rollout_Total": total_count,
                "Outer/Deployment_Iteration": getattr(self, "iteration", 0), # Link to the current outer system iteration.
                **source_metrics,
            })
        except:
            pass
        gating = getattr(self, "metacognitive_gating_manager", None)
        if gating is not None:
            from muse.metacognitive_gating.learning_evidence import collect_training_usage_contexts
            gating.training_usage_contexts = collect_training_usage_contexts(
                aggregated_results, sampled_tasks,
                previous_contexts=getattr(gating, "training_usage_contexts", {}))
        return dict(aggregated_results)

    def _resolve_internalization_tasks(
        self,
        task_ids: List[str],
    ) -> Tuple[List[Task], List[str]]:
        """Resolve full Task objects across active, soft, archived, and retired pools."""
        task_lookup: Dict[str, Task] = {}
        for pool in (
            getattr(self, "train_tasks", None) or [],
            getattr(self, "test_tasks", None) or [],
        ):
            for task in pool:
                tid = str(getattr(task, "task_id", "") or "")
                if tid:
                    task_lookup.setdefault(tid, task)

        manager = getattr(self, "supervision_generation_manager", None)
        if manager is not None:
            for task in getattr(manager, "_synthetic_tasks", None) or []:
                tid = str(getattr(task, "task_id", "") or "")
                if tid:
                    task_lookup.setdefault(tid, task)
            for archived_pool in getattr(manager, "_archived_synthetic_tasks", None) or []:
                for task in archived_pool or []:
                    tid = str(getattr(task, "task_id", "") or "")
                    if tid:
                        task_lookup.setdefault(tid, task)

            soft_pool = getattr(manager, "soft_pool_lifecycle", None)
            soft_task_fn = getattr(soft_pool, "task", None) if soft_pool is not None else None
            retired_archive = getattr(manager, "_retired_task_archive", None) or {}
            for raw_tid in task_ids:
                tid = str(raw_tid)
                if tid in task_lookup:
                    continue
                if callable(soft_task_fn):
                    soft_task = soft_task_fn(tid)
                    if soft_task is not None:
                        task_lookup[tid] = soft_task
                        continue
                record = retired_archive.get(tid) if isinstance(retired_archive, dict) else None
                task_payload = record.get("task") if isinstance(record, dict) else None
                if isinstance(task_payload, dict):
                    task_lookup[tid] = Task(
                        task_id=str(task_payload.get("task_id") or tid),
                        env_type=task_payload.get("env_type", self.env_type),
                        open_query=bool(task_payload.get("open_query", False)),
                        query=task_payload.get("query", None),
                        ground_truth=task_payload.get("ground_truth", None),
                        evaluator=task_payload.get("evaluator", "env"),
                        metadata=dict(task_payload.get("metadata") or {}),
                    )

        resolved_tasks: List[Task] = []
        skipped_synthetic_ids: List[str] = []
        for raw_tid in task_ids:
            tid = str(raw_tid)
            existing = task_lookup.get(tid)
            if existing is not None:
                resolved_tasks.append(copy.deepcopy(existing))
            elif tid.startswith("synth_"):
                skipped_synthetic_ids.append(tid)
            else:
                resolved_tasks.append(Task(task_id=raw_tid, env_type=self.env_type))
        return resolved_tasks, skipped_synthetic_ids

    def _verify_knowledge_internalization(self, task_ids: List[str], n_repeats: int = 8) -> Tuple[Dict[str, float], Dict[str, List[Dict]]]:
        """
        [Internalization Check] Validate knowledge internalization with stochastic rollouts.

        Repeat evaluation N times for each specified Task.
        [Fix] Partition round-robin so no task_id repeats within a batch,
              preventing Context Manager (CMT) conflicts inside the Agent.
        """
        if not task_ids:
            return {}, {}

        target_tasks_objs, skipped_synthetic_ids = self._resolve_internalization_tasks(task_ids)
        if skipped_synthetic_ids:
            self.logger.warning(
                f"[Internalization Verify] Skipping {len(skipped_synthetic_ids)} unrecoverable synthetic task(s) "
                f"without full task metadata: {skipped_synthetic_ids[:10]}"
            )
        if not target_tasks_objs:
            return {}, {}

        self.logger.info(f"🛡️ [Internalization Verify] Stress testing {len(target_tasks_objs)} tasks with {n_repeats} stochastic repeats...")

        all_task_infos = []

        for repeat_idx in range(n_repeats):
            for task_obj in target_tasks_objs:
                env_task_id = (task_obj.metadata or {}).get("source_task_id", task_obj.task_id)
                rollout_uid = f"{task_obj.task_id}_verify_{repeat_idx}_{uuid.uuid4().hex[:6]}"
                all_task_infos.append({
                    'task_id': task_obj.task_id,
                    'rollout_uid': rollout_uid,
                    'task_obj': task_obj,
                    'env_task_id': env_task_id,
                    'data_id': str_to_data_id(task_obj.task_id),
                    'rollout_id': f"verify_{repeat_idx}",
                    # Internalization is a closed-book test. Dynamic mode would
                    # retrieve the same assets whose removal is being judged.
                    'context_mode': 'static',
                    'static_assets': build_closed_book_assets(),
                })

        all_results = []
        total_items = len(all_task_infos)
        rm_type = self.config.get('engine', {}).get('rollout_manager', 'sync')

        with tqdm(total=total_items, desc="Internalization Check", unit="traj") as pbar:
            if rm_type == "async":
                random.shuffle(all_task_infos)
                all_results = self.rollout_manager.run_rollout(all_task_infos, is_eval=False, pbar=pbar)
            else:
                batch_size = self.eval_batch_size
                for i in range(0, total_items, batch_size):
                    chunk = all_task_infos[i : i + batch_size]
                    chunk_results = self.rollout_manager.run_rollout(chunk, is_eval=False, pbar=pbar)
                    all_results.extend(chunk_results)

        # Collect metrics.
        all_results_dict = defaultdict(list)
        stability_report = {}
        for res in all_results:
            all_results_dict[res['task_id']].append(res)

        for tid, res_list in all_results_dict.items():
            success_count = sum(1 for r in res_list if r.get('success', False) or r.get('score', 0.0) >= 1.0)
            sr = success_count / len(res_list) if len(res_list) > 0 else 0.0
            stability_report[tid] = sr

        return stability_report, all_results_dict


    def _prune_knowledge_base(self):
        """
        [Knowledge Flow] Prune experiences and principles for mastered tasks.

        Logic:
            1. Identify tasks associated with current Experiences AND Principles.
            2. Sample a subset of these tasks.
            3. Robust Evaluate (Stochastic, N times).
            4. If SR >= Threshold, Soft Decay their entries in both managers.
               (Hard pruning for Principles happens automatically during capacity checks).
        """

        # =========================================================
        # Part A: Principle Pruning (Soft Decay)
        # =========================================================
        if self.config.get("engine", {}).get(
            "evolve_general_principles", False
        ) and hasattr(self.agent, "general_principle_manager"):
            principle_cfg: Dict = self.config.get(
                "general_principles", {}
            ).get("pruning", {})
            if principle_cfg.get("enabled", False):
                # 1. Extract associated task IDs.
                principle_tids = [p.get('source_task_id', None) for p in self.agent.general_principle_manager.principles]
                # Filter non-task IDs such as None, 'manual', and 'unknown'.
                principle_tids = list(set([tid for tid in principle_tids if tid and tid not in ('manual', 'unknown', None)]))

                if principle_tids:
                    # 2. Check internalization stochastically.
                    n_repeats_p = principle_cfg.get("n_repeats", 4)
                    threshold_p = principle_cfg.get("threshold", 0.7)

                    self.logger.info(f"🧹 [Pruning] Checking {len(principle_tids)} tasks for Principle internalization...")
                    principle_stability_map, _ = self._verify_knowledge_internalization(principle_tids, n_repeats=n_repeats_p)

                    # 3. Select mastered tasks.
                    principle_mastered_tids = []
                    for tid, sr in principle_stability_map.items():
                        if sr >= threshold_p:
                            principle_mastered_tids.append(tid)

                    # 4. Apply score decay (Soft Decay).
                    if principle_mastered_tids:
                        decay_factor_p = principle_cfg.get("decay_factor", 0.8)
                        self.agent.general_principle_manager.deprecate_principles_by_source(
                            principle_mastered_tids,
                            decay_factor=decay_factor_p
                        )

                        self.logger.info(f"📉 [Pruning] Principles decayed for {len(principle_mastered_tids)} mastered tasks.")

        # =========================================================
        # Part B: Experience Pruning (Soft Decay + Cleanup)
        # =========================================================
        # experience pruning config
        if self.config.get("engine", {}).get("evolve_experience", False) and hasattr(self.agent, "experience_manager"):
            prune_cfg: Dict = self.config.get("experience", {}).get("pruning", {})

            # Check the enable flag.
            if not prune_cfg.get("enabled", False):
                return

            # Check that ExperienceManager is ready.
            if not self.agent.experience_manager or not hasattr(self.agent.experience_manager, "task_experience_index"):
                return

            task_count = prune_cfg.get("task_count", 32)
            n_repeats = prune_cfg.get("n_repeats", 4)
            mastery_threshold = prune_cfg.get("threshold", 0.7)
            decay_factor = prune_cfg.get("decay_factor", 0.5)
            penalty = prune_cfg.get("penalty", 0.2)

            # 1. Sample tasks with memories from the ExperienceManager index.
            candidate_tids = list(self.agent.experience_manager.task_experience_index.keys())

            if not candidate_tids:
                return

            # Sample randomly to avoid the cost of checking every task each time.
            if len(candidate_tids) > task_count:
                sampled_tids = random.sample(candidate_tids, task_count)
            else:
                sampled_tids = candidate_tids

            self.logger.info(f"🧹 [Pruning] Selecting {len(sampled_tids)} tasks from {len(candidate_tids)} candidates (with experiences) for stability check.")

            # 2. Validate stochastically for stability.
            stability_map, _ = self._verify_knowledge_internalization(sampled_tids, n_repeats=n_repeats)

            # 3. Select mastered tasks.
            mastered_task_ids = []
            for tid, sr in stability_map.items():
                if sr >= mastery_threshold:
                    mastered_task_ids.append(tid)

            self.logger.info(f"🧹 [Pruning] Experience Analysis: {len(mastered_task_ids)}/{len(sampled_tids)} tasks mastered (SR>={mastery_threshold}).")

            if not mastered_task_ids:
                return

            # 4. Prune.
            if self.config.get("engine", {}).get("evolve_experience", False):
                if hasattr(self.agent.experience_manager, "deprecate_task_experiences"):
                    # 1. Apply soft score decay.
                    self.agent.experience_manager.deprecate_task_experiences(
                        mastered_task_ids,
                        decay_factor=decay_factor,
                        penalty=penalty
                    )
                    # 2. Remove items with scores below the threshold.
                    self.agent.experience_manager.prune_experiences()


    # =========================================================================
    #                               Supervision Generation Integration (Task Generation)
    # =========================================================================

    def _should_run_supervision(self, routing_plan):
        """Return whether an enabled capability route can consume SG tasks."""
        supervision_config = self.config.get("supervision_generator", {})
        if not supervision_config.get(
            "enabled",
            False,
        ):
            return False
        controlled_maintenance = supervision_config.get(
            "metacognitive_controlled_maintenance",
            False,
        )
        if not isinstance(controlled_maintenance, bool):
            raise ValueError(
                "supervision_generator."
                "metacognitive_controlled_maintenance must be a boolean"
            )
        if not (
            controlled_maintenance
            and get_metacognitive_gating_config(self.config).get(
                "enabled",
                False,
            )
        ):
            return True
        return any(
            bool(routing_plan.get(route_name, False))
            for route_name in (
                "evolve_experience",
                "evolve_principle",
                "evolve_toolset",
                "evolve_model",
            )
        )

    def _generate_supervision(self):
        return self.agent.inference_runtime.run_sync(
            self._generate_supervision_async()
        )

    def _probe_supervision_mastery(self):
        """Probe active synthetic tasks at a completed Evolution boundary."""
        manager = self.supervision_generation_manager
        if manager is None or not manager.has_synthetic_tasks:
            return {}
        model_path = str(
            getattr(self.agent, "model_path", None)
            or self.config.get("agent", {}).get("model_path", "")
        )
        diagnostics = self.agent.inference_runtime.run_sync(
            manager.async_probe_active_pool_mastery(
                agent=self.agent,
                evolve_iteration=int(self.evolve_iteration),
                model_path=model_path,
            )
        )
        self.tracker.log(
            {
                "Middle/SupervisionGeneration_Mastery_Probe_Selected_Count": int(
                    diagnostics.get("selected_count", 0)
                ),
                "Middle/SupervisionGeneration_Mastery_Probe_Complete_Count": int(
                    diagnostics.get("complete_count", 0)
                ),
                "Middle/SupervisionGeneration_Mastery_Probe_Incomplete_Count": int(
                    diagnostics.get("incomplete_count", 0)
                ),
                "Middle/SupervisionGeneration_Mastery_Probe_Recorded_Task_Count": int(
                    diagnostics.get("recorded_task_count", 0)
                ),
                "Middle/SupervisionGeneration_Mastery_Probe_Candidate_Count": int(
                    diagnostics.get("candidate_count", 0)
                ),
            }
        )
        return diagnostics

    async def _generate_supervision_async(self):
        """
        [Evolution Operator] Supervision Generation: augment training tasks with synthetic tasks.

        Metacognitive-controlled mode first checks soft-pool, proactive retirement,
        and full-pool refresh events with a side-effect-free plan, reusing the cache when none occur.
        When the compatibility flag or Metacognitive is disabled, preserve the legacy probe,
        retire, refresh, and cache ordering.
        """
        if self.supervision_generation_manager is None:
            return

        # Progressive guidance: check whether the current iteration meets the activation condition.
        if not self.supervision_generation_manager.should_activate(self.evolve_iteration):
            self.logger.info(
                f"[SG] Skipping Supervision Generation: "
                f"current iter {self.evolve_iteration} < "
                f"min_model_iteration {self.supervision_generation_manager.min_model_iteration}"
            )
            return

        current_supervision_model_path = str(
            getattr(self.agent, "model_path", None)
            or self.config.get("agent", {}).get("model_path", "")
        )

        supervision_config = self.config.get("supervision_generator", {})
        controlled_maintenance = supervision_config.get(
            "metacognitive_controlled_maintenance",
            False,
        )
        if not isinstance(controlled_maintenance, bool):
            raise ValueError(
                "supervision_generator."
                "metacognitive_controlled_maintenance must be a boolean"
            )
        controlled_maintenance = bool(
            controlled_maintenance
            and get_metacognitive_gating_config(self.config).get(
                "enabled",
                False,
            )
        )

        # Load a persisted active pool before planning so a no-event cycle can
        # reuse it without invoking any SG inference path.
        if (
            controlled_maintenance
            and getattr(self.supervision_generation_manager, "_synthetic_tasks", None) is None
            and not self.supervision_generation_manager.has_synthetic_tasks
        ):
            cache_path = self.config.get("supervision_generator", {}).get(
                "cache_path",
                None,
            )
            if cache_path:
                cache_location = Path(cache_path)
                load_file = (
                    cache_location
                    / "final_synthetic_tasks_for_training.json"
                    if cache_location.is_dir()
                    else cache_location
                )
                if load_file.exists():
                    self.logger.info(
                        f"[SG] Loading cached synthetic tasks from {load_file}"
                    )
                    self.supervision_generation_manager.load_synthetic_tasks(
                        str(load_file)
                    )

        if controlled_maintenance:
            maintenance_plan = (
                self.supervision_generation_manager.plan_maintenance(
                    evolve_iteration=self.evolve_iteration,
                    model_path=current_supervision_model_path,
                )
            )
            probe_soft_pool = maintenance_plan.probe_soft_pool
            retire_mastered = maintenance_plan.retire_mastered
            refresh_pool = maintenance_plan.refresh_pool
            self.logger.info(
                "[SG][MaintenancePlan] mode=metacognitive_controlled "
                f"probe_soft_pool={probe_soft_pool} "
                f"retire_mastered={retire_mastered} "
                f"refresh_pool={refresh_pool}"
            )
        else:
            probe_soft_pool = callable(
                getattr(
                    self.supervision_generation_manager,
                    "async_probe_soft_pool",
                    None,
                )
            )
            retire_mastered = callable(
                getattr(
                    self.supervision_generation_manager,
                    "async_retire_mastered_tasks",
                    None,
                )
            )
            refresh_pool = bool(
                self.supervision_generation_manager.has_pending_refresh
            )
            self.logger.info(
                "[SG][MaintenancePlan] mode=legacy "
                f"probe_soft_pool={probe_soft_pool} "
                f"retire_mastered={retire_mastered} "
                f"refresh_pool={refresh_pool}"
            )

        if probe_soft_pool:
            soft_pool_diagnostics = (
                await self.supervision_generation_manager.async_probe_soft_pool(
                    agent=self.agent,
                    evolve_iteration=self.evolve_iteration,
                    model_path=current_supervision_model_path,
                )
            )
            self.tracker.log(
                {
                    "Middle/SupervisionGeneration_SoftPool_Probe_Selected_Count": int(
                        soft_pool_diagnostics.get("selected_count", 0)
                    ),
                    "Middle/SupervisionGeneration_SoftPool_Probe_Complete_Count": int(
                        soft_pool_diagnostics.get("complete_count", 0)
                    ),
                    "Middle/SupervisionGeneration_SoftPool_Activated_Count": int(
                        soft_pool_diagnostics.get("activated_count", 0)
                    ),
                    "Middle/SupervisionGeneration_SoftPool_Retired_Mastered_Count": int(
                        soft_pool_diagnostics.get("retired_mastered_count", 0)
                    ),
                    "Middle/SupervisionGeneration_SoftPool_Retired_No_Value_Count": int(
                        soft_pool_diagnostics.get("retired_no_value_count", 0)
                    ),
                }
            )

        if retire_mastered and not refresh_pool:
            retirement_diagnostics = (
                await self.supervision_generation_manager.async_retire_mastered_tasks(
                    agent=self.agent,
                    evolve_iteration=self.evolve_iteration,
                    model_path=current_supervision_model_path,
                    replay_task_remover=getattr(
                        self.trainer,
                        "remove_replay_tasks",
                        None,
                    ),
                    replay_task_restorer=getattr(
                        self.trainer,
                        "restore_replay_tasks",
                        None,
                    ),
                )
            )
            self.tracker.log(
                {
                    "Middle/SupervisionGeneration_Retirement_Candidate_Count": int(
                        retirement_diagnostics.get("candidate_count", 0)
                    ),
                    "Middle/SupervisionGeneration_Retirement_Verified_Count": int(
                        retirement_diagnostics.get("verified_count", 0)
                    ),
                    "Middle/SupervisionGeneration_Retired_Count": int(
                        retirement_diagnostics.get("retired_task_count", 0)
                    ),
                    "Middle/SupervisionGeneration_Replay_Cleanup_Failed_Count": int(
                        bool(
                            retirement_diagnostics.get(
                                "replay_cleanup_failed",
                                False,
                            )
                        )
                    ),
                }
            )

        replenish = getattr(self.supervision_generation_manager, "request_replenishment", None)
        if callable(replenish):
            replenish(
                model_path=current_supervision_model_path,
                evolve_iteration=self.evolve_iteration,
                active_consumers=getattr(self, "_supervision_active_consumers", None),
            )
            refresh_pool = bool(self.supervision_generation_manager.has_pending_refresh)
        if refresh_pool:
            self.logger.info("[SG] Refreshing pool for promotion or consumer shortage")
            tasks = await self.supervision_generation_manager.async_refresh_synthetic_tasks(
                agent=self.agent,
                source_task_ids=list(getattr(
                    self, "supervision_source_task_ids",
                    [task.task_id for task in self.train_tasks],
                )),
                oracle_tasks=self.train_tasks,
                save_root=self.run_dir / "supervision_generation",
                replay_task_remover=getattr(
                    self.trainer,
                    "remove_replay_tasks",
                    None,
                ),
                replay_task_restorer=getattr(
                    self.trainer,
                    "restore_replay_tasks",
                    None,
                ),
            )
            self.tracker.log(self.supervision_generation_manager.get_funnel_metrics())
            return tasks

        if (
            self.supervision_generation_manager.has_synthetic_tasks
            or getattr(self.supervision_generation_manager, "_synthetic_tasks", None) is not None
        ):
            gate = getattr(self.supervision_generation_manager, "last_refresh_gate_diagnostics", {})
            self.logger.info(
                f"[SG] Reusing {len(self.supervision_generation_manager._synthetic_tasks)} "
                f"cached synthetic tasks; replenishment={gate.get('reason', 'not_requested')}."
            )
            self.tracker.log(self.supervision_generation_manager.get_funnel_metrics())
            self.tracker.log({
                "Middle/SupervisionGeneration_Replenishment_Cooldown": int(
                    gate.get("reason") == "replenishment_interval_below_minimum"
                ),
            })
            return

        # Legacy mode keeps the original cache ordering: lifecycle maintenance
        # runs first, then a configured disk cache is loaded if no active pool
        # exists. Controlled mode already loaded before planning above.
        if not controlled_maintenance:
            cache_path = supervision_config.get("cache_path", None)
            if cache_path:
                cache_location = Path(cache_path)
                load_file = (
                    cache_location
                    / "final_synthetic_tasks_for_training.json"
                    if cache_location.is_dir()
                    else cache_location
                )
                if load_file.exists():
                    self.logger.info(
                        f"[SG] Loading cached synthetic tasks from {load_file}"
                    )
                    self.supervision_generation_manager.load_synthetic_tasks(
                        str(load_file)
                    )
                    self.tracker.log(
                        self.supervision_generation_manager.get_funnel_metrics()
                    )
                    return

        self.logger.info(f"[SG] Running Supervision Generation pipeline...")

        # Ensure the Agent has loaded vLLM, which exploration and induction both require.
        if self.config.get("engine", {}).get("rollout_manager") == "async":
            await self.rollout_manager.async_ensure_backend()
        elif not hasattr(self.agent, 'llm') or self.agent.llm is None:
            self.agent.reload_agent(model_path=self.agent.model_path)

        source_task_ids = list(getattr(
            self, "supervision_source_task_ids",
            [task.task_id for task in self.train_tasks],
        ))
        save_dir = str(self.run_dir / "supervision_generation")

        resume_file = None
        if self.config.get("supervision_generator", {}).get("resume_checkpoint_path"):
            resume_file = str(Path(save_dir) / self.config["supervision_generator"]["resume_checkpoint_path"])

        synthetic_tasks = await self.supervision_generation_manager.async_generate_synthetic_tasks(
            agent=self.agent,
            source_task_ids=source_task_ids,
            save_dir=save_dir,
            resume_file=resume_file,
            oracle_tasks=self.train_tasks,
            generator_model_path=self.config.get("agent", {}).get(
                "model_path"
            ),
            evolve_iteration=self.evolve_iteration,
        )
        # Persist synthetic tasks to disk (generate_synthetic_tasks already writes pre/post-filter records).
        saved_path = self.supervision_generation_manager.save_synthetic_tasks(save_dir)

        self.logger.info(
            f"[SG] Supervision Generation complete. "
            f"Generated {len(synthetic_tasks)} synthetic tasks. "
            f"Saved to: {saved_path}"
        )
        self.tracker.log(self.supervision_generation_manager.get_funnel_metrics())

    def _get_mixed_train_tasks(
        self,
        *,
        consumer: Optional[str] = None,
    ) -> List[Task]:
        """
        Return the mixed training task list (original + synthetic).

        Return the original training tasks when Supervision Generation is disabled or no synthetic tasks exist.
        Leave the task pool unchanged. Limited-Oracle experiments log task manifests for each consumer.
        """
        mixed_tasks = self.train_tasks
        if self.supervision_generation_manager and self.supervision_generation_manager.has_synthetic_tasks:
            mixed_tasks = self.supervision_generation_manager.mix_tasks(
                self.train_tasks,
                evolve_iteration=self.evolve_iteration,
                consumer=consumer,
            )
        if "oracle_supervision" in self.config.get("training", {}):
            oracle_ids = [task.task_id for task in self.train_tasks]
            oracle_id_set = set(oracle_ids)
            synthetic_ids = [task.task_id for task in mixed_tasks if task.task_id not in oracle_id_set]
            record = {
                "evolve_iteration": self.evolve_iteration, "consumer": consumer or "shared",
                "oracle_task_ids": oracle_ids, "synthetic_task_ids": synthetic_ids,
                "oracle_task_count": len(oracle_ids), "synthetic_task_count": len(synthetic_ids),
                "mixed_task_count": len(mixed_tasks),
                "full_pool_rollouts": self.config.get("engine", {}).get("use_all_train_tasks", False),
            }
            self.artifact_writer.submit_json(
                self.run_dir / "supervision_generation" / f"consumption_iteration_{self.evolve_iteration}_{consumer or 'shared'}.json",
                record,
            )
        return mixed_tasks

    def _update_experience_utility_from_rollouts(
        self,
        rollout_results: Dict[str, List[Dict]],
        *,
        phase_label: str,
    ) -> Dict[str, Any]:
        """Update Experience utility from task-relative dynamic training changes."""
        manager = getattr(self.agent, "experience_manager", None)
        if manager is None:
            return {}

        current_task_scores = {
            str(task_id): (
                sum(float(result.get("score", 0.0)) for result in results)
                / len(results)
            )
            for task_id, results in rollout_results.items()
            if results
        }
        previous_task_scores = dict(
            getattr(manager, "previous_task_scores", {}) or {}
        )
        signal_result = compute_task_delta_utility_signals(
            current_task_scores,
            previous_task_scores,
        )
        emitted_by_tid = collect_dynamic_experience_ids_by_tid(rollout_results)
        update_records = []
        for task_id, utility_signal in signal_result.signals.items():
            experience_ids = list(emitted_by_tid.get(task_id, ()))
            if not experience_ids:
                continue
            old_scores = {
                experience.get("experience_id"): float(experience.get("score", 0.0))
                for experience in manager.experiences
                if experience.get("experience_id") in set(experience_ids)
            }
            updated_count = manager.update_stats_from_signal(
                experience_ids,
                utility_signal,
            )
            if not updated_count:
                continue
            new_scores = {
                experience.get("experience_id"): float(experience.get("score", 0.0))
                for experience in manager.experiences
                if experience.get("experience_id") in set(experience_ids)
            }
            update_records.append(
                {
                    "task_id": task_id,
                    "previous_task_score": previous_task_scores.get(task_id),
                    "current_task_score": current_task_scores[task_id],
                    "task_delta": (
                        current_task_scores[task_id]
                        - previous_task_scores[task_id]
                    ),
                    "global_delta": signal_result.global_delta,
                    "utility_signal": utility_signal,
                    "experience_ids": experience_ids,
                    "old_scores": old_scores,
                    "new_scores": new_scores,
                }
            )

        manager.previous_task_scores.update(current_task_scores)
        summary = {
            "phase": phase_label,
            "common_task_count": len(signal_result.common_task_ids),
            "global_delta": signal_result.global_delta,
            "insufficient_history": signal_result.insufficient_history,
            "skipped_without_history": sorted(
                set(current_task_scores) - set(signal_result.signals)
            ),
            "updates": update_records,
        }
        experience_record_dir = Path(self.run_dir) / "experience"
        experience_record_dir.mkdir(parents=True, exist_ok=True)
        counters = getattr(self, "_experience_utility_artifact_counters", {})
        artifact_index = int(counters.get(phase_label, 0))
        counters[phase_label] = artifact_index + 1
        self._experience_utility_artifact_counters = counters
        artifact_name = (
            f"iteration_{int(getattr(self, 'evolve_iteration', 0))}_"
            f"{phase_label}_utility_{artifact_index}.json"
        )
        self.artifact_writer.submit_json(
            experience_record_dir / artifact_name,
            summary,
        )
        self.logger.info(
            f"[Experience utility] phase={phase_label} common_tasks={len(signal_result.common_task_ids)} global_delta={signal_result.global_delta:.4f} "
            f"updated_tasks={len(update_records)} insufficient_history={signal_result.insufficient_history}"
        )
        return summary

    # =========================================================================
    #                               Module Evolution
    # =========================================================================


    def evolve_component(self, name, *, rollout_num=None):
        """Run one symbolic component using the existing data, context and audit path."""
        budgets = self._component_rollout_requirements()
        if name not in budgets:
            raise ValueError(f"Expected a symbolic component in {sorted(budgets)}, got {name!r}")
        if rollout_num is None:
            rollout_num = budgets[name]
        if not isinstance(rollout_num, int) or isinstance(rollout_num, bool) or rollout_num <= 0:
            raise ValueError("rollout_num must be a positive integer")
        return self._run_component_evolver(self.components[name], rollout_num=rollout_num)

    def _evolution_run_context(self, task_pool) -> EvolutionRunContext:
        return EvolutionRunContext(
            task_pool=tuple(task_pool),
            evolve_iteration=int(getattr(self, "evolve_iteration", 0)),
            deployment_iteration=int(getattr(self, "iteration", 0)),
        )

    def _component_rollout_requirements(self) -> Dict[str, int]:
        return component_rollout_requirements(
            rollout_num=int(
                self.config.get("training", {}).get("rollout_num", 4)
            )
        )

    def _run_component_evolver(self, evolver, *, rollout_num=None):
        """Schedule one component with only data and immutable run context."""
        task_pool = self._get_mixed_train_tasks(consumer="symbolic")
        rollout_results = {}
        if rollout_num is not None:
            rollout_results = self.run_training_set_exploration(
                max_sampled_task_num=self.config["engine"].get(
                    "max_sampled_task_num", 200
                ),
                n_samples_per_task=rollout_num,
                task_pool=task_pool,
            )
        result = self.agent.inference_runtime.run_sync(
            evolver.evolve(
                rollout_results,
                self._evolution_run_context(task_pool),
            )
        )
        self._record_component_verification(evolver, result)
        return result

    def _record_component_verification(self, evolver, result):
        from muse.metacognitive_gating.learning_evidence import summarize_verification
        module = next((name for name in ("experience", "principle", "toolset")
                       if evolver is self.components.instances.get(name)), "unknown")
        payload = result if isinstance(result, dict) else {}
        directory = {"principle": "principles", "toolset": "tools", "experience": "experience"}.get(module)
        writer = getattr(self, "artifact_writer", None)
        if writer is not None:
            writer.flush()
        if directory:
            path = Path(self.run_dir) / directory / "evolution" / f"iteration_{self.evolve_iteration}_static_ab.json"
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
        summary = {"module": module, "evolve_iteration": self.evolve_iteration,
                   "status": payload.get("status", "verified" if payload else "no_candidates"),
                   **summarize_verification(payload)}
        history = getattr(self, "_gating_component_feedback", [])
        self._gating_component_feedback = (history + [summary])[-12:]



    def _evolve_model_weights(self, base_model_path: str):
        """Schedule model-parameter evolution through its dedicated Evolver."""
        return self.model_weight_evolver.evolve(
            evolve_iteration=int(self.evolve_iteration),
            base_model_path=base_model_path,
            task_pool=tuple(self._get_mixed_train_tasks(consumer="trainer")),
            collect_rollouts=self.run_training_set_exploration,
        )

    def _restore_exploration_model_state(
        self,
        *,
        global_best,
        candidate_model_path,
        decision,
        converged: bool,
    ) -> bool:
        """Discard an EXPLORE Actor/Ref without reverting Symbolic stores."""
        if (
            decision is not MetricDecision.EXPLORE
            or not candidate_model_path
            or converged
        ):
            return False
        global_best.restore_model_state(
            agent=self.agent,
            trainer=self.trainer,
            config=self.config,
            model_runtime=self.model_runtime,
        )
        return True


    # =========================================================================
    #  Core Evolution Loop
    # =========================================================================

    def _write_global_best_decision_record(
        self,
        record: Dict[str, Any],
        *,
        evolve_iteration: int,
    ) -> Path:
        record_dir = Path(self.run_dir) / "global_best"
        record_dir.mkdir(parents=True, exist_ok=True)
        record_path = record_dir / f"iteration_{evolve_iteration}_decision.json"
        self.artifact_writer.submit_json(record_path, record)
        return record_path

    def _write_experience_frequency_record(
        self,
        *,
        phase: str,
        emitted_by_tid: Dict[str, Tuple[str, ...]],
    ) -> Path:
        counters = getattr(self, "_experience_frequency_artifact_counters", {})
        artifact_index = int(counters.get(phase, 0))
        counters[phase] = artifact_index + 1
        self._experience_frequency_artifact_counters = counters
        record_dir = Path(self.run_dir) / "experience"
        record_dir.mkdir(parents=True, exist_ok=True)
        record_path = record_dir / (
            f"iteration_{int(getattr(self, 'evolve_iteration', 0))}_"
            f"{phase}_frequency_{artifact_index}.json"
        )
        manager = self.agent.experience_manager
        record = {
            "phase": phase,
            "evolve_iteration": int(getattr(self, "evolve_iteration", 0)),
            "logical_task_count": len(emitted_by_tid),
            "emitted_by_tid": emitted_by_tid,
            "experiences": [
                {
                    "experience_id": experience.get("experience_id"),
                    "training_retrieval_count": int(
                        experience.get("training_retrieval_count", 0)
                    ),
                    "test_retrieval_count": int(
                        experience.get("test_retrieval_count", 0)
                    ),
                    "retrieval_count": int(
                        experience.get("retrieval_count", 0)
                    ),
                    "raw_training_emission_count": int(
                        experience.get("raw_training_emission_count", 0)
                    ),
                    "frequency": float(experience.get("frequency", 0.0)),
                }
                for experience in manager.experiences
            ],
        }
        self.artifact_writer.submit_json(record_path, record)
        return record_path

    def _record_metacognitive_decision(
        self, routing: Dict[str, bool], *, monitoring: bool = False,
    ) -> None:
        record = build_decision_record(
            self.metacognitive_gating_manager, routing, monitoring=monitoring,
        )
        self.metacognitive_decision_round = getattr(self, "metacognitive_decision_round", 0) + 1
        record.update(
            run_id=self.run_id,
            decision_round=self.metacognitive_decision_round,
            deployment_iteration=self.iteration,
            evolution_iteration=self.evolve_iteration,
        )
        path = Path(self.run_dir) / "metacognitive" / f"decision_{self.metacognitive_decision_round:06d}.json"
        self.artifact_writer.submit_json(path, record)
        # Persist the decision before any expensive evolution or network upload.
        self.artifact_writer.flush()
        self.logger.info(
            f"[Metacognitive] Round={record['decision_round']} "
            f"source={record['diagnosis_source']} "
            f"activation={record['activation_vector']} "
            f"order={record['module_order']} record={path}"
        )
        for key, detail in record["routes"].items():
            self.logger.info(
                f"[Metacognitive] {key}: active={int(detail['effective_enabled'])} "
                f"diagnosed={detail['diagnosed_enabled']} "
                f"reason={detail['effective_reason']} "
                f"diagnosis_reason={detail['diagnosis_reason']} "
                f"evidence={detail['evidence_task_ids']}"
            )
        try:
            # Let the backend allocate its global step, shared with other metrics.
            self.tracker.log_with_text(
                decision_metrics(record),
                {"Metacognitive/Decision": json.dumps(record, ensure_ascii=False, indent=2)},
            )
        except Exception as exc:
            self.logger.warning(f"Metacognitive tracking failed; full record saved at {path}: {exc}")

    def _diagnose_evolution_routing(self) -> Dict[str, bool]:
        """Synchronously obtain the effective routing for the current window."""
        manager = self.metacognitive_gating_manager
        training_tasks = list(getattr(self, "train_tasks", ()))
        mixed_tasks = getattr(self, "_get_mixed_train_tasks", None)
        if callable(mixed_tasks):
            training_tasks = mixed_tasks(consumer="symbolic")
        # Match Principle distillation's actual training pool, including SG
        # tasks and their source environments, without admitting eval IDs.
        manager.training_task_ids = {str(task.task_id) for task in training_tasks}
        manager.training_task_ids.update(
            str((getattr(task, "metadata", None) or {})["source_task_id"])
            for task in training_tasks
            if (getattr(task, "metadata", None) or {}).get("source_task_id")
        )
        manager.decision_context = dict(getattr(self, "_gating_decision_context", {}))
        manager.component_feedback = list(getattr(self, "_gating_component_feedback", []))
        routing = self.agent.inference_runtime.run_sync(manager.diagnose_and_route())
        self._record_metacognitive_decision(routing)
        return routing

    def _reroute_after_evaluation(
        self,
        evaluation_results: List[Dict[str, Any]],
    ) -> Dict[str, bool]:
        """Feed fresh evaluation evidence to Gating before the next route."""
        manager = self.metacognitive_gating_manager
        # Candidate outcomes remain available for metrics; only deployed
        # evidence may advance the diagnostic window's task rotation.
        manager.update_evaluation(evaluation_results, select_window=False)
        deployed_results = getattr(self, "_gating_deployed_results", None)
        manager.set_deployed_window(
            deployed_results if deployed_results is not None else evaluation_results
        )
        return self._diagnose_evolution_routing()

    def _prune_evolution_checkpoints(self, run_save_dir, global_best):
        """Prune archives only once deployment, rollback and SG probing settle."""
        keep = self.config.get('training', {}).get('checkpoint_every_evolution', True)
        if keep is not False:
            return
        try:
            trainer_snapshot = self._trainer_snapshot()
            paths = [self.config.get('agent', {}).get('model_path'),
                     getattr(self.agent, 'model_path', None), global_best.model_path,
                     getattr(getattr(self, 'model_runtime', None), '_reference_model_path', None)]
            for snapshot in (trainer_snapshot, global_best.trainer_snapshot or {},
                             global_best.agent_snapshot or {}):
                paths.extend(value for key, value in snapshot.items()
                             if key.endswith('_path') and isinstance(value, (str, Path)))
            for owner in (self.agent, self.trainer):
                for name in ('tokenizer', 'processor'):
                    value = getattr(getattr(owner, name, None), 'name_or_path', None)
                    if isinstance(value, (str, Path)):
                        paths.append(value)
            sg = getattr(self, 'supervision_generation_manager', None)
            paths.extend((getattr(sg, 'pool_model_path', None),
                          getattr(getattr(sg, '_pending_refresh', None), 'model_path', None)))
            prune_evolution_checkpoints(run_save_dir, keep_every_evolution=keep,
                                        protected_paths=paths, logger=self.logger)
        except Exception as error:
            # Retention must not turn a successful deployment into an aborted run.
            self.logger.warning(f'[CheckpointRetention] Skipping cleanup: {error}')

    def _evolve(self):
        return self.recipe.evolve(self)

    def _trainer_snapshot(self):
        return self.trainer.create_snapshot() if self.trainer is not None else {}

    def run(self):
        self.logger.info(f"Starting MUSE Online Evolution Loop...")
        run_mode = str(
            self.config.get("engine", {}).get("run_mode", "evolution_once")
        ).strip().lower()
        if run_mode == "evaluation":
            self.run_full_evaluation(evolved=False, stage_label="base_model")
            return
        if run_mode == "evolution_once":
            self._evolve()
            return
        if run_mode != "online":
            raise ValueError(
                "engine.run_mode must be 'evolution_once', 'evaluation' or 'online', "
                f"got {run_mode!r}"
            )

        while self.iteration < self.config['engine'].get('max_iterations', 400):

            # 1. Fetch test-set batch tasks sequentially.
            # The pointer wraps around automatically.
            # batch_task_ids = self._get_next_batch_tasks(self.eval_batch_size)
            batch_infos = self._get_next_batch_task_infos(self.eval_batch_size)
            batch_task_ids = [info["task_id"] for info in batch_infos]
            log_semantic(self.logger, "metacognitive", f"Metacognitive deployment window: iteration {self.iteration}, tasks {batch_task_ids[0]} ... {batch_task_ids[-1]}")

            # 2. batch eval
            # batch_results = self._step_wise_batch_rollout(batch_task_ids, is_eval=True)
            batch_results = self.evaluate_tasks(
                task_infos=batch_infos,
                tool_utility_scope=TOOL_UTILITY_SCOPE_TEST_DYNAMIC,
            )

            self.metacognitive_gating_manager.update_window(batch_results)

            self.iteration += len(batch_task_ids)

            current_sr = self.metacognitive_gating_manager.get_moving_average_sr()
            batch_successes = sum(bool(result.get("success", False)) for result in batch_results)
            batch_sr = batch_successes / len(batch_results) if batch_results else 0.0

            should_evolve = self.metacognitive_gating_manager.should_evolve()
            log_semantic(self.logger, "report", f"Metacognitive Window Complete. Batch SR: {batch_sr:.2%} ({batch_successes}/{len(batch_results)}) | Window SR: {current_sr:.2%} | Window Size: {len(self.metacognitive_gating_manager.window_history)} | Evolution Trigger: {'yes' if should_evolve else 'no'}", report=True)
            if not should_evolve:
                self._record_metacognitive_decision({}, monitoring=True)
            try:
                self.tracker.log({
                    "Outer/Deployment_Iteration": self.iteration,
                    "Outer/Window_Moving_Average_SR": current_sr,
                    "Outer/Evolve_Triggered": int(should_evolve),
                })
            except Exception as exc:
                self.logger.warning(f"Metacognitive window tracking failed: {exc}")
            if should_evolve:
                from muse.metacognitive_gating.structured_routing import MetacognitiveDiagnosisError
                try:
                    self._evolve()
                except MetacognitiveDiagnosisError as exc:
                    self.logger.error(f"[MetacognitiveGating] {exc} Continuing online collection for fresh evidence.")

    def close(self) -> None:
        try:
            # The coordinator must detach the shared Broker while the rollout
            # loop is still alive, then release VERL/vLLM workers.
            self.model_runtime.close()
        finally:
            try:
                shutdown = getattr(self.rollout_manager, "shutdown", None)
                if callable(shutdown):
                    shutdown()
            finally:
                try:
                    close_agent = getattr(self.agent, "close", None)
                    if callable(close_agent):
                        close_agent()
                finally:
                    try:
                        close_environment = getattr(self.env_manager, "close", None)
                        if callable(close_environment):
                            close_environment()
                    finally:
                        try:
                            self.artifact_writer.close()
                        finally:
                            if self.run_log_capture is not None:
                                self.run_log_capture.close()
