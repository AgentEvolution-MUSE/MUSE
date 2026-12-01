import copy
import dataclasses
import os
import shutil
from pathlib import Path
from functools import partial
from typing import Optional

import torch
from accelerate import init_empty_weights
from loguru import logger
from muse.model_weight_trainer.checkpoint_storage import require_checkpoint_space
from omegaconf import OmegaConf, open_dict
from torch.distributed.device_mesh import init_device_mesh
from transformers import GenerationConfig
from verl.checkpoint_engine import CheckpointEngineRegistry
from verl.single_controller.base.decorator import Dispatch, register
from verl.trainer.distillation import distillation_ppo_loss
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_device_name
from verl.utils.fsdp_utils import get_fsdp_full_state_dict, fsdp_version
from verl.utils.import_utils import import_external_libs
from verl.utils.memory_utils import aggressive_empty_cache
from verl.utils.transformers_compat import (
    drop_tied_target_keys,
    get_auto_model_for_vision2seq,
)
from verl.workers.config import (
    ActorConfig,
    DistillationConfig,
    HFModelConfig,
    MtpConfig,
    RolloutConfig,
    TrainingWorkerConfig,
)
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker
from verl.workers.rollout.base import BaseRollout, get_rollout_class
from verl.workers.utils.losses import ppo_loss

from muse.model_weight_trainer.phase_residency import PhaseResidencyController
from muse.model_weight_trainer.fsdp2_offload_compat import (
    initialize_fsdp2_cpu_offload_state,
    install_fsdp2_offload_weight_export_compat,
)
from muse.model_weight_trainer.reference_sync import sync_module_state
RED = "\033[31m"
RESET = "\033[0m"

class MUSEWorker(ActorRolloutRefWorker):
    """
    Extend the upstream Verl 0.8.0 ActorRolloutRefWorker.
    Primarily retain helpers for custom weight saving and environment checks.
    """
    def __init__(self, *args, **kwargs):
        # Compatibility: convert dict input into OmegaConf
        args_list = list(args)
        if len(args_list) > 0 and isinstance(args_list[0], dict):
            args_list[0] = OmegaConf.create(args_list[0])
            args = tuple(args_list)

        if 'config' in kwargs and isinstance(kwargs['config'], dict):
            kwargs['config'] = OmegaConf.create(kwargs['config'])

        super().__init__(*args, **kwargs)

        # # =================================================================
        # # [Runtime patch] Fix the verl 0.8.0 protocol compatibility bug at runtime
        # # Resolve the for-char-in-string crash caused by passing DataProto as TensorDict
        # # =================================================================
        # import verl.utils.tensordict_utils as tu
        # if not hasattr(tu, "_muse_patched"):
        #     original_pop = tu.pop
        #     original_get = tu.get

        #     def safe_pop(data, key, default=None):
        #         if hasattr(data, "batch"): # Check whether this is a DataProto
        #             if key in data.batch: return data.batch.pop(key)
        #             if key in data.non_tensor_batch: return data.non_tensor_batch.pop(key)
        #             if key in data.meta_info: return data.meta_info.pop(key)
        #             return default
        #         return original_pop(data, key, default)

        #     def safe_get(data, key, default=None):
        #         if hasattr(data, "batch"): # Check whether this is a DataProto
        #             if key in data.batch: return data.batch.get(key)
        #             if key in data.non_tensor_batch: return data.non_tensor_batch.get(key)
        #             if key in data.meta_info: return data.meta_info.get(key)
        #             return default
        #         return original_get(data, key, default)

        #     tu.pop = safe_pop
        #     tu.get = safe_get
        #     tu._muse_patched = True
        #     logger.info("🔧 [Hotfix] Successfully patched verl.utils.tensordict_utils for DataProto.")

    def _get_fsdp_model(self):
        """
        [Core fix] Dynamically locate FSDP/ZeRO model objects.
        Search all candidate locations to support underlying naming conventions from verl 0.7.x through 0.8.0.dev0.
        """
        import torch.nn as nn

        candidates = []

        # 1. Try the 0.8.0 actor internal architecture
        if hasattr(self, "actor") and self.actor is not None:
            if hasattr(self.actor, "engine") and self.actor.engine is not None:
                # Common variable names within the engine
                candidates.append(("self.actor.engine.module", getattr(self.actor.engine, "module", None)))
                candidates.append(("self.actor.engine.model", getattr(self.actor.engine, "model", None)))
                candidates.append(("self.actor.engine._model", getattr(self.actor.engine, "_model", None)))

                # The engine itself may be an FSDP-wrapped nn.Module
                if isinstance(self.actor.engine, nn.Module):
                    candidates.append(("self.actor.engine (self)", self.actor.engine))

            # The model may also be attached directly to the actor
            candidates.append(("self.actor.model", getattr(self.actor, "model", None)))
            candidates.append(("self.actor.module", getattr(self.actor, "module", None)))

        # 2. Try legacy 0.7.1 attributes for compatibility
        candidates.append(("self.actor_module_fsdp", getattr(self, "actor_module_fsdp", None)))
        candidates.append(("self.module", getattr(self, "module", None)))

        # 3. Iterate candidates and return the first actual PyTorch model
        for name, obj in candidates:
            if obj is not None and isinstance(obj, nn.Module):
                # Found the actual model
                logger.info(f"Find the model: {name}")
                return obj

        # ==========================================
        # Detailed debugging: print the attribute tree if no model was found
        # ==========================================
        try:
            tree_info = f"Worker Keys: {list(self.__dict__.keys())}"
            if hasattr(self, "actor") and self.actor is not None:
                tree_info += f" | Actor Keys: {list(self.actor.__dict__.keys())}"
                if hasattr(self.actor, "engine") and self.actor.engine is not None:
                    tree_info += f" | Engine Keys: {list(self.actor.engine.__dict__.keys())}"
            logger.error(f"❌ [CRITICAL] Could not find any PyTorch Module! {tree_info}")
        except Exception as e:
            logger.error(f"❌ [CRITICAL] Failed to print object tree: {e}")

        return None

    def _get_unwrap_model(self, fsdp_model):
        """
        Unwrap FSDP to retrieve the original HuggingFace model for config and save_pretrained access.
        Support FSDP1 and FSDP2.
        """
        if fsdp_version(fsdp_model) == 1:
            # FSDP1-specific unwrapping attribute
            return getattr(fsdp_model, "_fsdp_wrapped_module", fsdp_model)
        else:
            # FSDP2 (PyTorch >= 2.x) exposes the outer model directly as an nn.Module
            return fsdp_model

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def enter_muse_training_phase(self) -> None:
        self._phase_residency.enter_training()
        aggressive_empty_cache(force_sync=True)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare_muse_rollout_phase(self) -> None:
        self._phase_residency.prepare_rollout()
        aggressive_empty_cache(force_sync=True)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def finish_muse_rollout_phase(self) -> None:
        self._phase_residency.finish_rollout()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def refresh_muse_reference_from_actor(self) -> None:
        """Refresh the frozen Ref from Actor at an Evolution boundary."""
        actor = getattr(self, "actor", None)
        reference = getattr(self, "ref", None)
        actor_engine = getattr(actor, "engine", None)
        reference_engine = getattr(reference, "engine", None)
        actor_module = getattr(actor_engine, "module", None)
        reference_module = getattr(reference_engine, "module", None)
        if actor_module is None or reference_module is None:
            raise RuntimeError(
                "VERL does not expose Actor/Ref engine modules; "
                "cannot refresh Ref in memory"
            )
        sync_module_state(actor_module, reference_module)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        logger.info(f"[MUSEWorker] Ref refreshed from current Actor in memory")



    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, path: str):
        """
        [Worker-side execution] Override the heavyweight upstream save_checkpoint.
        Extract, clean, and merge model weights only, then save directly in a minimal vLLM-readable format.
        """

        # 1. Retrieve the FSDP model instance
        fsdp_model = self._get_fsdp_model()
        if fsdp_model is None:
            logger.error(f"[Rank {torch.distributed.get_rank()}] No FSDP model found!")
            return

        # 2. Collect all CPU weights, internally gathered to rank 0
        cpu_state_dict = get_fsdp_full_state_dict(fsdp_model, offload_to_cpu=True, rank0_only=True)
        # logger.info(f"model_weight_keys: {cpu_state_dict.keys()}")
        # 3. Only rank 0 writes to disk
        if torch.distributed.get_rank() == 0 and cpu_state_dict:
            require_checkpoint_space(
                Path(path).parent,
                sum(tensor.numel() * tensor.element_size() for tensor in cpu_state_dict.values()),
            )
            # --- Calculate the hash fingerprint ---
            # sha256 = hashlib.sha256()
            # for key in sorted(cpu_state_dict.keys()):
            #     if isinstance(cpu_state_dict[key], torch.Tensor):
            #         sha256.update(cpu_state_dict[key].float().cpu().numpy().tobytes())
            # final_source_hash = sha256.hexdigest()

            # logger.info(f"🔍 {RED}[Worker Save] Final check before HF write: {final_source_hash}{RESET}")

            # --- Clean the old directory and prepare to write ---
            if os.path.exists(path):
                shutil.rmtree(path)
            os.makedirs(path, exist_ok=True)

            # # Core operation: remove all FSDP wrapper prefixes
            # clean_state_dict = {}
            # for k, v in cpu_state_dict.items():
            #     clean_k = k.replace("_fsdp_wrapped_module.", "")
            #     clean_state_dict[clean_k] = v

            model_config = fsdp_model.config
            unwrap_model = self._get_unwrap_model(fsdp_model)
            generation_config = None
            if unwrap_model.can_generate() and hasattr(model_config, "name_or_path") and model_config.name_or_path:
                try:
                    # Some model's name_or_path is empty if not initialized from pretrained,
                    # in this cases, we don't save generation config.
                    generation_config = GenerationConfig.from_pretrained(model_config.name_or_path)
                    generation_config.save_pretrained(path)
                except Exception:
                    # if the generation config isn't available, we don't save it
                    pass

            if "ForTokenClassification" in model_config.architectures[0]:
                from transformers import AutoModelForTokenClassification
                logger.info(f"load AutoModelForTokenClassification")

                auto_model_cls = AutoModelForTokenClassification
            elif "ForCausalLM" in model_config.architectures[0]:
                from transformers import AutoModelForCausalLM


                auto_model_cls = AutoModelForCausalLM
                logger.info(f"load AutoModelForCausalLM")
            elif "ForConditionalGeneration" in model_config.architectures[0]:
                auto_model_cls = get_auto_model_for_vision2seq()
                # if "qwen3_5" in model_config.architectures[0].lower():
                #     from transformers import Qwen3_5ForConditionalGeneration
                #     auto_model_cls = Qwen3_5ForConditionalGeneration
                # else:
                #     auto_model_cls = get_auto_model_for_vision2seq()
            else:
                raise NotImplementedError(f"Unknown architecture {model_config['architectures']}")

            with init_empty_weights():
                save_model = auto_model_cls.from_config(
                    model_config, torch_dtype=torch.bfloat16, trust_remote_code=True
                )

            if save_model.can_generate():
                if generation_config is not None:
                    save_model.generation_config = generation_config
                logger.info(
                    f"Warning: {self.__class__.__name__}.save_checkpoint: Generation config file not found "
                    f"in, using a generation config created from the model config when saving hf_model."
                )

            # drop_tied_target_keys(cpu_state_dict, unwrap_model, model_config)
            drop_tied_target_keys(cpu_state_dict, save_model, model_config)
            # save_model.save_pretrained(path, state_dict=clean_state_dict)

            # with torch.device("cpu"):
            #     # Note: select the AutoModel class appropriate for the model type
            #     # AutoModelForCausalLM is recommended for Qwen3.5
            #     save_model = AutoModelForCausalLM.from_config(model_config, trust_remote_code=True)

            # missing, unexpected = save_model.load_state_dict(clean_state_dict, strict=False)
            # if missing:
            #     self.logger.warning(f"Missing keys: {missing}")

            # 5. Save
            os.makedirs(path, exist_ok=True)
            save_model.save_pretrained(path, state_dict=cpu_state_dict, safe_serialization=True, max_shard_size="5GB")
            # unwrap_model.save_pretrained(path, state_dict=cpu_state_dict, safe_serialization=True, max_shard_size="5GB")
            logger.info(f"✅ [Worker Save] Clean Model saved to {path} using fresh instance.")
            del cpu_state_dict
            del save_model
            del unwrap_model
            # Retrieve the underlying HuggingFace model to call save_pretrained
            # raw_model = self._get_unwrap_model(fsdp_model)

            # if isinstance(raw_model, PreTrainedModel) or hasattr(raw_model, "save_pretrained"):
            #     # Save safely as safetensors and automatically generate index.json
            #     raw_model.save_pretrained(
            #         path,
            #         state_dict=clean_state_dict,
            #         safe_serialization=True,
            #         max_shard_size="5GB"
            #     )
            #     if hasattr(raw_model, "config"):
            #         raw_model.config.save_pretrained(path)
            #     logger.info(f"✅ [Worker Save] Clean Safetensors saved to {path}")
            # else:
            #     torch.save(clean_state_dict, os.path.join(path, "pytorch_model.bin"))

        # Synchronize so all ranks resume only after disk writing completes
        if torch.distributed.is_initialized():
            torch.distributed.barrier()


    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        model_config: HFModelConfig = omega_conf_to_dataclass(self.config.model)
        # 1. build reference model
        if "ref" in self.role:
            # Align ref batch-size settings with actor configuration
            with open_dict(self.config.ref):
                self.config.ref.ppo_mini_batch_size = self.config.actor.ppo_mini_batch_size
                self.config.ref.ppo_micro_batch_size = self.config.ref.pop("log_prob_micro_batch_size", None)
                self.config.ref.ppo_micro_batch_size_per_gpu = self.config.ref.pop(
                    "log_prob_micro_batch_size_per_gpu", None
                )
                self.config.ref.use_dynamic_bsz = self.config.ref.pop("log_prob_use_dynamic_bsz", False)
                self.config.ref.ppo_max_token_len_per_gpu = self.config.ref.pop("log_prob_max_token_len_per_gpu", None)
            ref_config: ActorConfig = omega_conf_to_dataclass(self.config.ref)

            # The ref model does not need to enable MTP; force it to false.
            # ref_config.model_config = copy.deepcopy(model_config)
            # [Core fix] Read the Ref path from a safe top-level field
            # Read the Ref path injected by ModelRuntimeCoordinator when starting workers
            ref_model_path_str = self.config.get("__muse_ref_path__", None)

            if ref_model_path_str:

                # Copy the actor model_config as the base
                # ref_model_config = copy.deepcopy(model_config)
                # Override the model path
                # ref_model_config.path = ref_model_path_str
                # ref_model_config = dataclasses.replace(model_config, path=ref_model_path_str)
                ref_model_config = dataclasses.replace(
                    model_config,
                    path=ref_model_path_str,
                    local_path=ref_model_path_str,             # Override the local cache path
                    hf_config_path=ref_model_path_str,         # Override the config.json path
                    local_hf_config_path=ref_model_path_str,   # Override the local config.json path
                    tokenizer_path=ref_model_path_str,
                    local_tokenizer_path=ref_model_path_str
                )
                if str(ref_model_path_str) != str(model_config.path):
                    logger.info(
                        f"[MUSEWorker] Frozen Ref path differs from Actor: "
                        f"{ref_model_path_str}"
                    )
            else:
                logger.info(f"🛡️ [MUSEWorker] No divergent Ref path found. Falling back to Actor path.")
                ref_model_config = copy.deepcopy(model_config)
            ref_config.model_config = ref_model_config
            ref_config.model_config.mtp = MtpConfig(enable=False)

            # construct TrainingWorkerConfig
            ref_training_config = TrainingWorkerConfig(
                model_type=ref_config.model_config.get("model_type", "language_model"),
                model_config=ref_config.model_config,
                engine_config=ref_config.engine,
                optimizer_config=ref_config.optim,
                checkpoint_config=ref_config.checkpoint,
            )

            # assign engine configs
            ref_training_config.engine_config.use_dynamic_bsz = self.config.ref.use_dynamic_bsz
            ref_training_config.engine_config.infer_max_token_len_per_gpu = self.config.ref.ppo_max_token_len_per_gpu
            ref_training_config.engine_config.infer_micro_batch_size_per_gpu = (
                self.config.ref.ppo_micro_batch_size_per_gpu
            )
            ref_training_config.engine_config.use_remove_padding = model_config.get("use_remove_padding", False)

            self.ref = TrainingWorker(config=ref_training_config)
            self.ref.reset()
            ref_native_cpu_offload = bool(
                fsdp_version(self.ref.engine.module) == 2
                and (
                    getattr(
                        self.ref.engine,
                        "_uses_fsdp2_cpu_offload_policy",
                        False,
                    )
                    or getattr(
                        ref_training_config.engine_config,
                        "offload_policy",
                        False,
                    )
                    or getattr(
                        ref_training_config.engine_config,
                        "forward_only",
                        False,
                    )
                )
            )
            if initialize_fsdp2_cpu_offload_state(
                self.ref.engine,
                enabled=ref_native_cpu_offload,
            ):
                logger.info(
                    f"[MUSEWorker] Initialized Ref FSDP2 CPU-offload state "
                    f"before its first forward"
                )
            self.set_dispatch_collect(mesh_name="ref", **self.ref.get_dispatch_collect())

        # 2. build actor model
        if "actor" in self.role:
            actor_config: ActorConfig = omega_conf_to_dataclass(self.config.actor)
            actor_config.model_config = model_config
            distillation_config: Optional[DistillationConfig] = (
                omega_conf_to_dataclass(self.distillation_config) if self.distillation_enabled else None
            )

            actor_training_config = TrainingWorkerConfig(
                model_type=actor_config.model_config.get("model_type", "language_model"),
                model_config=actor_config.model_config,
                engine_config=actor_config.engine,
                optimizer_config=actor_config.optim,
                checkpoint_config=actor_config.checkpoint,
            )

            assert self.config.actor.use_dynamic_bsz == self.config.rollout.log_prob_use_dynamic_bsz

            # assign engine configs
            actor_training_config.engine_config.use_dynamic_bsz = self.config.actor.use_dynamic_bsz
            actor_training_config.engine_config.infer_max_token_len_per_gpu = (
                self.config.rollout.log_prob_max_token_len_per_gpu
            )
            actor_training_config.engine_config.infer_micro_batch_size_per_gpu = (
                self.config.rollout.log_prob_micro_batch_size_per_gpu
            )
            actor_training_config.engine_config.max_token_len_per_gpu = self.config.actor.ppo_max_token_len_per_gpu
            actor_training_config.engine_config.micro_batch_size_per_gpu = (
                self.config.actor.ppo_micro_batch_size_per_gpu
            )
            actor_training_config.engine_config.use_remove_padding = model_config.get("use_remove_padding", False)

            if self.config.actor.use_dynamic_bsz:
                assert self.config.rollout.log_prob_max_token_len_per_gpu is not None
                assert self.config.actor.ppo_max_token_len_per_gpu is not None
            else:
                assert self.config.rollout.log_prob_micro_batch_size_per_gpu is not None
                assert self.config.actor.ppo_micro_batch_size_per_gpu is not None
            if self.distillation_enabled:
                self.loss_fn = partial(
                    distillation_ppo_loss, config=actor_config, distillation_config=distillation_config
                )
            else:
                self.loss_fn = partial(ppo_loss, config=actor_config)
            self.actor = TrainingWorker(config=actor_training_config)
            self.actor.reset()
            native_cpu_offload = bool(
                fsdp_version(self.actor.engine.module) == 2
                and (
                    getattr(
                        self.actor.engine,
                        "_uses_fsdp2_cpu_offload_policy",
                        False,
                    )
                    or getattr(
                        actor_training_config.engine_config,
                        "offload_policy",
                        False,
                    )
                )
            )
            if initialize_fsdp2_cpu_offload_state(
                self.actor.engine,
                enabled=native_cpu_offload,
            ):
                logger.info(
                    f"[MUSEWorker] Initialized FSDP2 CPU-offload state "
                    f"before rollout weight export"
                )
            if install_fsdp2_offload_weight_export_compat(
                self.actor.engine,
                enabled=native_cpu_offload,
            ):
                logger.info(
                    f"[MUSEWorker] Enabled FSDP2 offload-compatible "
                    f"weight export"
                )
            self.actor.set_loss_fn(self.loss_fn)
            self._phase_residency = PhaseResidencyController(self.actor)
            self.set_dispatch_collect(mesh_name="actor", **self.actor.get_dispatch_collect())

        # 3. build rollout engine
        if "rollout" in self.role:
            rollout_config: RolloutConfig = omega_conf_to_dataclass(self.config.rollout)

            # Build rollout device mesh
            # 3.1 build rollout device mesh (sglang need only)
            infer_tp = rollout_config.tensor_model_parallel_size * rollout_config.data_parallel_size
            infer_pp = rollout_config.pipeline_model_parallel_size
            infer_world_size = infer_tp * infer_pp
            dp = self.world_size // infer_world_size
            assert self.world_size % infer_world_size == 0, (
                f"rollout world_size: {self.world_size} is not divisible by infer_world_size: {infer_world_size}"
            )
            rollout_device_mesh = init_device_mesh(
                get_device_name(), mesh_shape=(dp, infer_tp, infer_pp), mesh_dim_names=["dp", "infer_tp", "infer_pp"]
            )

            # 3.2 initialize rollout engine
            rollout_cls: type[BaseRollout] = get_rollout_class(rollout_config.name, rollout_config.mode)
            self.rollout = rollout_cls(
                config=rollout_config, model_config=model_config, device_mesh=rollout_device_mesh
            )

            # used for LoRA (base_sync_done is unused in merge-only mode but kept for Phase 2 adapter path)
            self.base_sync_done: bool = "dummy" not in self.config.rollout.load_format
            self.layered_summon = self.config.rollout.get("layered_summon", False)
            self.peft_merge: bool = model_config.lora.get("merge", False)

        # 4. build checkpoint engine
        if "actor" in self.role:
            checkpoint_engine_config = omega_conf_to_dataclass(self.config.rollout.checkpoint_engine)
            backend = checkpoint_engine_config.backend
            bucket_size = checkpoint_engine_config.update_weights_bucket_megabytes << 20
            engine_kwargs = checkpoint_engine_config.engine_kwargs.get(backend, {})
            # If custom_backend_module is set, import it so plugins can register
            # in CheckpointEngineRegistry before the backend is instantiated.
            import_external_libs(checkpoint_engine_config.custom_backend_module or None)
            self.checkpoint_engine = CheckpointEngineRegistry.new(
                backend, is_master=(torch.distributed.get_rank() == 0), bucket_size=bucket_size, **engine_kwargs
            )

        # Free cached GPU memory so colocated vLLM processes can see it via cudaMemGetInfo
        aggressive_empty_cache(force_sync=True)
