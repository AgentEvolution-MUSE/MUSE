import numpy as np
import math
from typing import List, Dict, Any, Optional
from tensordict import TensorDict
from verl import DataProto
from transformers import Qwen2Tokenizer
from muse.legacy.schema.trajectory import Sample
from muse.model_weight_trainer.collation_tensors import collate_sample_tensors
from muse.model_weight_trainer.sample_cloning import clone_sample_with_zero_loss
from muse.model_weight_trainer.step_mapping import validate_sample_step_mapping


from loguru import logger


class MUSEDataCollator:
    def __init__(self, config: Dict, tokenizer: Qwen2Tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id

        # Training configuration
        self.group_size = config.get('training', {}).get('group_size', 4)

        # Distributed configuration
        trainer_config = config.get('training', {})
        # Calculate world size (total GPU count)
        n_gpus = trainer_config.get('n_gpus_per_node', 4)
        nnodes = trainer_config.get('nnodes', 1)
        self.world_size = n_gpus * nnodes

        train_batch_size = trainer_config.get('batch_size', 32)

        self.max_prompt_len = self.config.get("context_manager", {}).get("max_prompt_length", 8192)
        self.max_response_len = self.config.get("context_manager", {}).get("max_response_length", 24576)
        assert train_batch_size % self.group_size == 0, \
                f"[Critical] Train Batch Size ({train_batch_size}) must be divisible by Group Size ({self.group_size})."

        per_device_bs = train_batch_size // self.world_size

        assert per_device_bs % self.group_size == 0, \
                f"[Risk] Per-device batch size ({per_device_bs}) is not divisible by Group Size ({self.group_size}). "

    def process_rollout_results(self, rollout_results: Dict[str, List[Dict[str, Sample]]]) -> Optional[DataProto]:
        """
        [Main entry] Convert Engine rollout results into a VeRL-compatible DataProto.

        Args:
            rollout_results: Dictionary returned by Engine: {task_id: [ResultDict, ...]}

        Returns:
            DataProto: Data object containing TensorBatch, or None if no valid data exists
        """
        # 1. Group alignment (pad/truncate) -> flattened list
        # Represent failed trajectories as dummy samples with Mask=0
        flat_samples = self._align_and_flatten(rollout_results)
        logger.info(f"flat {len(flat_samples)} samples")
        if not flat_samples:
            logger.warning(f"[DataCollator] No valid samples found after alignment.")
            return None

        # 2. Distributed cropping (divisible by world size)
        # This prevents hangs during multi-GPU training
        cropped_samples = self._distributed_crop(flat_samples)
        logger.info(f"crop {len(flat_samples)} samples")

        if not cropped_samples:
            logger.warning(f"[DataCollator] All samples dropped during distributed cropping.")
            return None

        # 3. Tensor Assembly (Padding & Stacking)
        # Convert the Sample list into TensorBatch
        dataproto = self._samples_to_dataproto(cropped_samples)
        logger.info(f"obtain {len(dataproto)} samples")
        return dataproto

    def _align_and_flatten(self, results: Dict[str, List[Dict]]) -> List[Sample]:
        """
        Ensure each task has exactly group_size samples.
        - Too few samples: copy the last valid sample and set loss_mask to 0.
        - Too many samples: retain the first group_size samples.
        """
        flat_list = []

        for task_id, res_list in results.items():
            valid_samples = []

            # 1. Extract all valid Sample objects
            for r in res_list:
                # Engine returns training_sample as List[Sample] or None
                s_list = r.get('training_sample')

                # Check that the value is not None, is a list, and is nonempty
                if s_list and isinstance(s_list, list) and len(s_list) > 0:
                    s = s_list[0]
                    valid_samples.append(s)

            count = len(valid_samples)

            # Skip tasks whose rollouts all failed and produced no samples
            if count == 0:
                continue

            final_group = []

            # Case A: sufficient or excess samples -> truncate to the first N
            if count >= self.group_size:
                final_group = valid_samples[:self.group_size]

            # Case B: insufficient samples -> pad
            else:
                # Include all valid samples first
                final_group = valid_samples[:]
                num_needed = self.group_size - count

                # Copy the last valid sample as a template
                last_valid = valid_samples[-1]

                for _ in range(num_needed):
                    final_group.append(
                        clone_sample_with_zero_loss(
                            last_valid,
                            marker="group_alignment_padding",
                        )
                    )

            flat_list.extend(final_group)

        return flat_list

    def _distributed_crop(self, samples: List[Sample]) -> List[Sample]:
        """
        Ensure the sample count satisfies both constraints:
        1. Divisible by world size for distributed alignment.
        2. Divisible by group size to preserve complete groups.

        The total must therefore be a multiple of LCM(World_Size, Group_Size).
        """
        total_len = len(samples)

        # 1. Calculate the least common multiple (LCM)
        # LCM(a, b) = (a * b) // GCD(a, b)
        gcd_val = math.gcd(self.world_size, self.group_size)
        lcm_val = (self.world_size * self.group_size) // gcd_val

        # 2. Calculate the retained length, rounded down to an LCM multiple
        target_len = (total_len // lcm_val) * lcm_val

        remainder = total_len - target_len

        if remainder != 0:
            logger.info(
                f"[DataCollator] Dropping last {remainder} samples for integrity. "
                f"Original: {total_len}, Target: {target_len} (LCM of {self.world_size} & {self.group_size} is {lcm_val})."
            )
            # Truncate the tail
            samples = samples[:target_len]

        return samples

    def _samples_to_dataproto(self, samples: List[Sample]) -> DataProto:
        """
        Reproduce AgentEvolver samples_to_dataproto logic exactly.
        """
        # --- 1. Initialize lists ---
        step_ids_list = []
        steps_texts_list = []
        step_text_sources = []
        step_text_count_mismatches = []
        step_text_observation_nonempty_rates = []
        messages = []
        reward_scores = []
        task_ids = []
        rollout_ids = []
        extras = []
        rollout_uids = []

        # --- 2. Iterate Samples & Convert to Tensors ---
        for sample in samples:
            # Length Check
            assert len(sample.input_ids) == len(sample.attention_mask) == len(sample.position_ids) == len(sample.loss_mask)

            if len(sample.prompt_ids) > self.max_prompt_len:
                raise RuntimeError(f"Sample prompt length {len(sample.prompt_ids)} exceeds limit.")

            mapping_valid = validate_sample_step_mapping(sample)

            # Metadata
            task_ids.append(sample.task_id)
            rollout_ids.append(sample.rollout_id)
            rollout_uids.append(sample.rollout_uid)
            messages.append({"messages": sample.messages})
            reward_scores.append(sample.reward_scores)
            extras.append(sample.extras)

            # CMT records exact message spans as it concatenates sampled tokens.
            # Missing or inconsistent provenance is excluded, never reparsed.
            if mapping_valid:
                s_ids = list(sample.step_ids)
                s_texts = list(sample.steps)
                step_text_source = "message_token_spans"
            else:
                s_ids = [-1] * len(sample.response_ids)
                s_texts = []
                step_text_source = "invalid_mapping_or_sample"

            obs_nonempty = sum(1 for st in s_texts if str(st.get("observation", "")).strip())
            obs_nonempty_rate = float(obs_nonempty / len(s_texts)) if s_texts else 0.0


            step_ids_list.append(s_ids)
            steps_texts_list.append(s_texts)
            step_text_sources.append(step_text_source)
            step_text_count_mismatches.append(0 if mapping_valid else -1)
            step_text_observation_nonempty_rates.append(obs_nonempty_rate)

        tensor_batch = collate_sample_tensors(
            samples,
            step_ids=step_ids_list,
            pad_token_id=self.pad_token_id,
            max_prompt_len=self.max_prompt_len,
            max_response_len=self.max_response_len,
        )

        # --- 7. Build DataProto ---
        batch = TensorDict(tensor_batch, batch_size=len(samples))

        return DataProto(
            batch=batch,
            non_tensor_batch={
                "task_ids": np.array(task_ids),
                "rollout_uids":np.array(rollout_uids),
                "rollout_ids": np.array(rollout_ids),
                "messages": np.array(messages),
                "reward_scores": np.array(reward_scores),
                "extras": np.array(extras),
                "steps": np.array(steps_texts_list, dtype=object),
                "step_text_sources": np.array(step_text_sources, dtype=object),
                "step_text_count_mismatches": np.array(step_text_count_mismatches),
                "step_text_observation_nonempty_rates": np.array(step_text_observation_nonempty_rates),
            }
        )
