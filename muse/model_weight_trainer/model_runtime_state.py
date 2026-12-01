"""Shared model configuration and rollback state, independent of weight training.

The VERL configuration calculations are shared verbatim with the trainer so
memory-shared inference retains the paper runtime's topology and memory policy.
No reward calculator, replay buffer, or optimization facade is constructed here.
"""
from __future__ import annotations

import os
from typing import Dict
from hydra import compose, initialize_config_dir
import torch
import verl
from loguru import logger
from omegaconf import OmegaConf
from transformers import AutoProcessor, AutoTokenizer

from muse.configuration import (
    normalize_model_runtime_config,
    resolve_training_temperature,
)
from muse.model_weight_trainer.checkpoint_manager import TrainerCheckpointManager
from muse.model_weight_trainer.fused_ppo import build_fused_model_overrides
from muse.model_weight_trainer.verl_runtime_config import (
    remove_deprecated_global_micro_batch_sizes,
    resolve_dynamic_batching,
    resolve_model_memory_configuration,
    resolve_rollout_engine_options,
    resolve_rollout_topology,
)


class SharedModelRuntimeState:
    """Configuration, model artifacts and borrowed handles for a shared runtime."""

    def __init__(self, config, *, logger=logger):
        self.config = normalize_model_runtime_config(config)
        self.logger = logger
        self.device_name = "cuda"
        self.workers_started = False
        self.actor_wg = None
        self.ref_wg = None
        self.checkpoint_manager = TrainerCheckpointManager(logger=self.logger)
        self._set_default_config()
        self.logger.info(f"Loading tokenizer from {self.model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            self.logger.info("Successfully loaded multimodal AutoProcessor.")
        except Exception as error:
            self.logger.warning(f"No multimodal AutoProcessor found or failed to load: {error}")
            self.processor = None

    def _set_default_config(self):
        """
        [Configuration Manager - production-hardened version]
        """
        # =========================================================
        # 1. Read and validate base configuration
        # =========================================================
        agent_cfg: Dict = self.config.get('agent', {})
        train_cfg: Dict = self.config.setdefault('training', {})
        optim_cfg: Dict = train_cfg.get('optim', {})
        algo_cfg: Dict = train_cfg.setdefault('algorithm', {})

        # Resolve the model path
        self.model_path = agent_cfg.get('model_path')
        self.global_batch_size = train_cfg.get("batch_size", 32)
        self.epochs = train_cfg.get('actor', {}).get("ppo_epochs", 2)
        self.rollout_num = train_cfg.get('group_size', 4)
        if not self.model_path:
             self.model_path = train_cfg.get('actor', {}).get('model_path')

        if not self.model_path:
            raise ValueError("Critical: Model path not found! Please check 'agent.model_path' in your yaml.")

        # =========================================================
        # 2. Automatically inject resource pools (multi-GPU/multi-node topology)
        # =========================================================
        n_gpus_per_node = train_cfg.get('n_gpus_per_node', torch.cuda.device_count())
        nnodes = train_cfg.get('nnodes', 1)
        world_size = n_gpus_per_node * nnodes

        if world_size < 1: world_size = 1

        if 'resource_pool' not in train_cfg:
            train_cfg['resource_pool'] = {
                "default_pool": [n_gpus_per_node] * nnodes
            }
            self.logger.info(f"[Auto Config] Injected 'training.resource_pool': {n_gpus_per_node} GPUs (pool='default_pool')")

        if 'mapping' not in train_cfg:
            train_cfg['mapping'] = {
                "actor_rollout": "default_pool",
                "ref": "default_pool"
            }
            self.logger.info(f"[Auto Config] Injected 'training.mapping': Actor/Ref -> default_pool")

        # =========================================================
        # 3. Configure algorithm defaults
        # =========================================================
        self.config['algorithm'] = algo_cfg
        algo_cfg.setdefault('norm_adv_by_std_in_grpo', True)
        algo_cfg.setdefault('use_kl_in_reward', False)
        algo_cfg.setdefault('kl_penalty', 'low_var_kl')
        algo_cfg.setdefault('kl_ctrl', {'type': 'fixed', 'kl_coef': 0.001})
        algo_cfg.setdefault('use_step_reward', False)

        # =========================================================
        # 4. Automatically correct batch sizes (core global-scaling logic)
        # =========================================================
        user_actor_cfg: Dict = train_cfg.get('actor', {})
        raw_mini_bsz = user_actor_cfg.get('ppo_mini_batch_size', 8)
        raw_micro_bsz = user_actor_cfg.get('ppo_micro_batch_size_per_gpu', 1)

        global_micro_batch_size = raw_micro_bsz * world_size
        global_mini_batch_size = raw_mini_bsz

        if global_mini_batch_size < global_micro_batch_size:
            self.logger.warning(f"PPO Mini Batch ({global_mini_batch_size}) < Global Micro ({global_micro_batch_size}). Scaling up Mini Batch.")
            global_mini_batch_size = global_micro_batch_size

        if global_mini_batch_size % global_micro_batch_size != 0:
            new_mini = ((global_mini_batch_size // global_micro_batch_size) + 1) * global_micro_batch_size
            self.logger.warning(f"Aligning Mini Batch {global_mini_batch_size} -> {new_mini} to match Micro.")
            global_mini_batch_size = new_mini

        self.logger.info(f"[Auto Scale] World Size: {world_size} | Global Micro: {global_micro_batch_size} | Global Mini: {global_mini_batch_size}")
        strategy = user_actor_cfg.get('strategy', 'fsdp')
        use_dynamic_bsz = resolve_dynamic_batching(user_actor_cfg)
        fused_model_overrides = build_fused_model_overrides(user_actor_cfg)

        # =========================================================
        # 5. Build the deeply customized user configuration tree
        # =========================================================
        user_conf = OmegaConf.create()
        user_conf.model = OmegaConf.create({
            "path": self.model_path,
            "use_remove_padding": user_actor_cfg.get("use_remove_padding", True),
            **resolve_model_memory_configuration(user_actor_cfg),
            "trust_remote_code": user_actor_cfg.get("trust_remote_code", True),
            "use_shm": user_actor_cfg.get("use_shm", False),
            **fused_model_overrides,
        })

        # fsdp_wrap_policy = {"transformer_layer_cls_to_wrap": ['Qwen3_5DecoderLayer']} # Default
        # if "fsdp_config" in user_actor_cfg and "wrap_policy" in user_actor_cfg["fsdp_config"]:
        #     # Read ['Qwen3_5DecoderLayer'] from YAML
        #     fsdp_wrap_policy = user_actor_cfg["fsdp_config"]["wrap_policy"]

        # --- Actor Section ---
        user_conf.actor = OmegaConf.create({
            "strategy": strategy,
            # Apply corrected global values
            "ppo_mini_batch_size": global_mini_batch_size,
            # "ppo_micro_batch_size": global_micro_batch_size,
            # "ppo_micro_batch_size_per_gpu": global_micro_batch_size, # Redundant compatibility field
            # "ppo_micro_batch_size": global_micro_batch_size,
            "ppo_micro_batch_size_per_gpu": raw_micro_bsz,

            "grad_clip": user_actor_cfg.get("grad_clip", 1.0),
            "ppo_epochs": user_actor_cfg.get("ppo_epochs", 2),
            "clip_ratio": user_actor_cfg.get("clip_ratio", 0.2),
            "clip_ratio_low": user_actor_cfg.get("clip_ratio_low", None),
            "clip_ratio_high": user_actor_cfg.get("clip_ratio_high", 0.28),

            "entropy_coeff": user_actor_cfg.get("entropy_coeff", 0.0),
            "use_kl_loss": user_actor_cfg.get("use_kl_loss", True),
            "kl_loss_coef": user_actor_cfg.get("kl_ctrl", {}).get("kl_coef", 0.001),
            "kl_loss_type": user_actor_cfg.get("kl_loss_type", "low_var_kl"),
            "loss_agg_mode": user_actor_cfg.get("loss_agg_mode", "token-mean"),

            "ulysses_sequence_parallel_size": user_actor_cfg.get("ulysses_sequence_parallel_size", 1),
            "entropy_from_logits_with_chunking": user_actor_cfg.get("entropy_from_logits_with_chunking", False), # Fix for the reported error
            "entropy_checkpointing": user_actor_cfg.get("entropy_checkpointing", False),
            "use_dynamic_bsz": use_dynamic_bsz,
            "use_remove_padding": user_actor_cfg.get("use_remove_padding", True),
            "checkpoint": user_actor_cfg.get("checkpoint", None),

            "optim": {
                "lr": float(optim_cfg.get("lr", 1e-6)),
                "weight_decay": float(optim_cfg.get("weight_decay", 1e-2)),
                # Fix the underlying error caused by a missing optimizer implementation
                "optimizer": "AdamW",
                "optimizer_impl": "torch.optim",
            },
            "fsdp_config": {
                "param_offload": user_actor_cfg.get("param_offload", False),
                "optimizer_offload": user_actor_cfg.get("optimizer_offload", False),
                "offload_policy": user_actor_cfg.get("offload_policy", False),
                "fsdp_size": -1,
                "forward_prefetch": user_actor_cfg.get("forward_prefetch", False),
                "model_dtype": agent_cfg.get("model_dtype", "bf16"),
                "mixed_precision": {
                    "param_dtype": train_cfg.get("mixed_precision", {}).get("param_dtype", "bf16"),
                    "reduce_dtype": train_cfg.get("mixed_precision", {}).get("reduce_dtype", "fp32"),
                    "buffer_dtype": train_cfg.get("mixed_precision", {}).get("buffer_dtype", "fp32")
                },
                # "wrap_policy": fsdp_wrap_policy,
            }
        })

        # --- Ref Section ---
        user_conf.ref = OmegaConf.create({
            # "log_prob_micro_batch_size": global_micro_batch_size,
            # "log_prob_micro_batch_size_per_gpu": global_micro_batch_size,
            "log_prob_micro_batch_size_per_gpu": raw_micro_bsz,
            "log_prob_max_token_len_per_gpu": user_actor_cfg.get("log_prob_max_token_len_per_gpu", 32768),
            "log_prob_use_dynamic_bsz": use_dynamic_bsz,
            "ulysses_sequence_parallel_size": user_actor_cfg.get("ulysses_sequence_parallel_size", 1),
            "entropy_from_logits_with_chunking": user_actor_cfg.get("entropy_from_logits_with_chunking", False),
            "entropy_checkpointing": user_actor_cfg.get("entropy_checkpointing", False),
            "use_remove_padding": user_actor_cfg.get("use_remove_padding", True),
            "checkpoint": None,
            "fsdp_config": {
                "param_offload": user_actor_cfg.get("param_offload_ref", True), # Offload Ref parameters to CPU by default to save GPU memory
                "offload_policy": user_actor_cfg.get("offload_policy", False),
                "fsdp_size": -1,
                "model_dtype": agent_cfg.get("model_dtype", "bf16"),
                "mixed_precision": {
                    "param_dtype": train_cfg.get("mixed_precision", {}).get("param_dtype", "bf16"),
                    "reduce_dtype": train_cfg.get("mixed_precision", {}).get("reduce_dtype", "fp32"),
                    "buffer_dtype": train_cfg.get("mixed_precision", {}).get("buffer_dtype", "fp32")
                },
                # "wrap_policy": fsdp_wrap_policy,
            }
        })

        # --- Rollout Section ---
        rollout_topology = resolve_rollout_topology(train_cfg)
        rollout_engine_options = resolve_rollout_engine_options(train_cfg)
        user_conf.rollout = OmegaConf.create({
            **rollout_topology,
            **rollout_engine_options,
            "name": train_cfg.get("rollout", {}).get("name", "vllm"), # Default to vllm
            "mode": train_cfg.get("rollout", {}).get("mode", "async"),
            "load_format": train_cfg.get("rollout", {}).get("load_format", "dummy"),
            "free_cache_engine": train_cfg.get("rollout", {}).get("free_cache_engine", True),
            "enforce_eager": train_cfg.get("rollout", {}).get(
                "enforce_eager", False
            ),
            "tensor_model_parallel_size": train_cfg.get("rollout", {}).get("tensor_model_parallel_size", 1),
            "gpu_memory_utilization": train_cfg.get("rollout", {}).get("gpu_memory_utilization", 0.4), # vLLM GPU memory allocation
            "max_num_seqs": train_cfg.get("rollout", {}).get(
                "max_num_seqs",
                self.config.get("rollout_runtime", {}).get("vllm", {}).get(
                    "max_num_seqs", self.config.get("env", {}).get("max_workers", 16)
                ),
            ),
            "max_num_batched_tokens": train_cfg.get("rollout", {}).get(
                "max_num_batched_tokens", 8192
            ),
            "max_model_len": train_cfg.get("rollout", {}).get(
                "max_model_len",
                self.config.get("context_manager", {}).get("max_model_len", 32768),
            ),
            "n": train_cfg.get("group_size", 4),
            "log_prob_micro_batch_size_per_gpu": raw_micro_bsz,
            "log_prob_use_dynamic_bsz": use_dynamic_bsz,
            "log_prob_max_token_len_per_gpu": user_actor_cfg.get("log_prob_max_token_len_per_gpu", 32768),
            "temperature": resolve_training_temperature(self.config),
            "top_k": train_cfg.get("rollout", {}).get("top_k", -1),
            "top_p": train_cfg.get("rollout", {}).get("top_p", 1.0),
            "prompt_length": train_cfg.get("rollout", {}).get("prompt_length", 16384),
            "response_length": train_cfg.get("rollout", {}).get("response_length", 16384),
            "do_sample": train_cfg.get("rollout", {}).get("do_sample", False)
        })
        # =========================================================
        # 6. Merge the Hydra base tree (key configuration fix)
        # =========================================================
        verl_path = os.path.dirname(verl.__file__)
        config_dir = os.path.join(verl_path, "trainer", "config")
        self.logger.info(f"🔍 Fetching vERL foundational configs from: {config_dir}")

        with initialize_config_dir(version_base=None, config_dir=config_dir):
            full_base_conf = compose(config_name="ppo_trainer")

        # Extract the core section and disable the structure lock to allow custom nodes
        base_conf = full_base_conf.actor_rollout_ref
        OmegaConf.set_struct(base_conf, False)

        # Merge the customized user tree into the base
        merged_conf = OmegaConf.merge(base_conf, user_conf)
        removed_micro_batch_keys = remove_deprecated_global_micro_batch_sizes(
            merged_conf
        )
        if removed_micro_batch_keys:
            self.logger.info(
                f"[Config Migration] Removed deprecated global micro-batch "
                f"keys: {sorted(removed_micro_batch_keys)}"
            )

        self.logger.info(
            "[vLLM Runtime Limits] "
            f"max_num_batched_tokens={merged_conf.rollout.max_num_batched_tokens} "
            f"max_num_seqs={merged_conf.rollout.max_num_seqs} "
            f"max_model_len={merged_conf.rollout.max_model_len}"
        )

        print(merged_conf)

        # Inject crash-prevention parameters that standard Struct merging cannot accommodate
        # Resolve Qwen FlashAttention dependencies and GPU memory spikes under FSDP
        # OmegaConf.update(merged_conf.model, "torch_dtype", "bfloat16", force_add=True)

        # =========================================================
        # [Patch] Remove deprecated batch size keys inherited from base_conf
        # =========================================================
        # if "ppo_micro_batch_size" in merged_conf.actor:
        #     del merged_conf.actor.ppo_micro_batch_size
        #     self.logger.info("🔧 [Patch] Removed deprecated 'actor.ppo_micro_batch_size'")

        # if "log_prob_micro_batch_size" in merged_conf.ref:
        #     del merged_conf.ref.log_prob_micro_batch_size
        #     self.logger.info("🔧 [Patch] Removed deprecated 'ref.log_prob_micro_batch_size'")

        # if "log_prob_micro_batch_size" in merged_conf.rollout:
        #     del merged_conf.rollout.log_prob_micro_batch_size
        #     self.logger.info("🔧 [Patch] Removed deprecated 'rollout.log_prob_micro_batch_size'")

        # Assign the final configuration
        self.actor_config = merged_conf
        self.ref_config = merged_conf.copy()

        fused_enabled = bool(merged_conf.model.get("use_fused_kernels", False))
        fused_backend = merged_conf.model.get("fused_kernel_options", {}).get("impl_backend", "torch")
        self.logger.info(
            f"[Fused PPO] use_fused_kernels={fused_enabled} | impl_backend={fused_backend}"
        )

        self.logger.info(f"✅ QwenTrainer configuration merged & verified (Hydra Base + Custom Scaling).")
        self._validate_config()


    def _validate_config(self):
        """
        [Configuration Validator]
        Validate consistency of key parameters between self.actor_config and self.config.
        Support the hybrid MUSETrainer configuration structure.
        """
        # Reference the configuration object generated in _set_default_config
        # Note: MUSETrainer self.actor_config includes all actor/ref/rollout configuration
        actor_conf = self.actor_config.actor
        ref_conf = self.actor_config.ref
        rollout_conf = self.actor_config.rollout

        # Base training configuration
        train_conf: Dict = self.config.get('training', {})
        n_gpus_per_node = train_conf.get('n_gpus_per_node', torch.cuda.device_count())
        nnodes = train_conf.get('nnodes', 1)
        n_gpus = n_gpus_per_node * nnodes

        self.logger.info(f"[Config Validation] Checking config for {n_gpus} GPUs...")

        # =========================================================
        # 1. Check strategy and parallelism (Megatron / FSDP)
        # =========================================================
        if actor_conf.strategy == "megatron":
            # MUSETrainer currently defaults to FSDP; retain this check for future extensions
            megatron_conf = actor_conf.get('megatron', {})
            pp_size = megatron_conf.get('pipeline_model_parallel_size', 1)
            tp_size = megatron_conf.get('tensor_model_parallel_size', 1)
            cp_size = megatron_conf.get('context_parallel_size', 1)

            model_parallel_size = tp_size * pp_size
            assert n_gpus % (model_parallel_size * cp_size) == 0, \
                f"n_gpus ({n_gpus}) must be divisible by MP ({model_parallel_size}) * CP ({cp_size})"

        # =========================================================
        # 2. Validate batch-size arithmetic
        # =========================================================
        # Helper: if both keys exist, their values must match because the configuration deliberately retains compatibility aliases
        def check_consistency(conf_section, key_base, section_name):
            val_base = conf_section.get(key_base)
            val_per_gpu = conf_section.get(f"{key_base}_per_gpu")

            if val_base is not None and val_per_gpu is not None:
                if val_base != val_per_gpu:
                     # Note: per_gpu stores the global value here; only check consistency
                    self.logger.warning(f"[{section_name}] {key_base} ({val_base}) != {key_base}_per_gpu ({val_per_gpu}). Ensure this is intended.")
        # Check Ref batch size
        if not ref_conf.get('use_dynamic_bsz', False):
             check_consistency(ref_conf, "log_prob_micro_batch_size", "Ref")

        # Check rollout batch size
        # Rollout always enables dynamic batch sizing here, so primarily check configuration presence
        if not rollout_conf.get('log_prob_use_dynamic_bsz', False):
             check_consistency(rollout_conf, "log_prob_micro_batch_size", "Rollout")

        # =========================================================
        # 3. Validate key parameter values
        # =========================================================
        # Loss Aggregation
        valid_agg_modes = [
            "token-mean", "seq-mean-token-sum",
            "seq-mean-token-mean", "seq-mean-token-sum-norm"
        ]
        if actor_conf.get("loss_agg_mode"):
            assert actor_conf.loss_agg_mode in valid_agg_modes, \
                f"Invalid loss_agg_mode: {actor_conf.loss_agg_mode}"

        # KL configuration warning
        algo_cfg = self.config['algorithm']
        if algo_cfg.get('use_kl_in_reward', False) and actor_conf.get('use_kl_loss', False):
            # This is a warning worth attention, not an error
            self.logger.warning(f"[Config Notice] Both 'use_kl_in_reward' and 'actor.use_kl_loss' are ENABLED. Double check if you want double KL penalty.")

        # Check Ulysses sequence parallelism
        # Sequence parallelism requires remove_padding to avoid incorrect computation
        def check_sp_padding(conf_section, name):
            if conf_section.get("ulysses_sequence_parallel_size", 1) > 1:
                use_rm_pad = self.actor_config.model.get("use_remove_padding", True)
                assert use_rm_pad, f"[{name}] When using sequence parallelism, you MUST enable 'model.use_remove_padding'."

        check_sp_padding(actor_conf, "Actor")
        check_sp_padding(ref_conf, "Ref")

        # =========================================================
        # 4. Check rollout sampling parameters
        # =========================================================
        # Non-greedy search (temperature > 0) requires valid top_k/p values
        if rollout_conf.get("do_sample", False):
            assert rollout_conf.temperature > 0, "Temperature must be > 0 when do_sample=True"

        self.logger.info(f"[validate_config] All configuration checks passed successfully!")


    def bind_training_workers(self, actor_worker_group, reference_worker_group):
        """Borrow worker handles owned by ModelRuntimeCoordinator."""
        if self.workers_started:
            raise RuntimeError("training workers are already bound")
        self.actor_wg = actor_worker_group
        self.ref_wg = reference_worker_group
        self.workers_started = True


    def unbind_training_workers(self):
        """Forget worker handles after their owning Coordinator releases them."""
        self.actor_wg = None
        self.ref_wg = None
        self.workers_started = False


    def create_snapshot(self) -> Dict:
        """Create serializable rollback metadata without copying weights."""
        snapshot = self.checkpoint_manager.create_snapshot(
            actor_model_path=str(self.actor_config.model.path),
            ref_model_path=str(self.ref_config.model.path),
            has_processor=getattr(self, "processor", None) is not None,
        )
        self.logger.info(f"[Trainer Snapshot] Created: {snapshot}")
        return snapshot


    def restore_from_snapshot(self, snapshot: Dict):
        """
        [Rollback] Restore the trainer configuration from a snapshot.

        ModelRuntimeCoordinator manages worker lifecycles; configuration restoration can run only
        after the coordinator has unbound the training workers.
        """
        if not snapshot:
            return

        if self.workers_started:
            raise RuntimeError(
                "release model runtime before restoring Trainer snapshot"
            )

        self.logger.warning(f"[Trainer Rollback] Restoring config from snapshot: {snapshot}")

        plan = self.checkpoint_manager.restore_plan(snapshot)
        prev_actor_path = plan.actor_model_path
        prev_ref_path = plan.ref_model_path

        if prev_actor_path:
            self.actor_config.model.path = prev_actor_path
            self.model_path = prev_actor_path

        if prev_ref_path:
            self.ref_config.model.path = prev_ref_path

        tokenizer_path = plan.tokenizer_model_path
        if tokenizer_path and hasattr(self, 'tokenizer'):
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                self.logger.info(f"[Trainer Rollback] Tokenizer reloaded from {tokenizer_path}")

                if plan.reload_processor:
                    self.processor = AutoProcessor.from_pretrained(tokenizer_path, trust_remote_code=True)
                    self.logger.info(f"[Trainer Rollback] AutoProcessor reloaded from {tokenizer_path}")

            except Exception as e:
                self.logger.warning(f"Failed to reload tokenizer during rollback: {e}")


        self.logger.info(f"[Trainer Rollback] Completed successfully.")

