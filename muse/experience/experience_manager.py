import copy
import json
import os
import logging
import threading
import torch
import torch.nn.functional as F
import numpy as np
from typing import Callable, List, Dict, Optional, Union, Set, Tuple
import uuid
import time
from sentence_transformers import SentenceTransformer, CrossEncoder
from muse.experience.experience_generator import ExperienceGenerator
from muse.experience.experience_policy import (
    build_experience_rerank_document,
    eligible_experience_indices,
    next_utility_lifecycle_state,
    record_dynamic_experience_retrievals,
    recompute_experience_frequencies,
    should_prune_experience,
)
from muse.experience.synthetic_guard import (
    is_synthetic_content, constraint_audit_passed, APPLICABILITY_PROMPT,
)
from loguru import logger

from collections import defaultdict
from pathlib import Path


class ExperienceManager:
    def __init__(self, config):
        """
        # Experience Manager with Hybrid GPU Loading and Utility Tracking.

        # Features
        1. Models loaded via device_map="auto" to utilize remaining VRAM across all cards.
        2. Maintains strict JSON schema for experiences.
        3. Supports Utility (score) and Frequency tracking for pruning.
        4. In-GPU Retrieval (Dot Product).

        # Experience Example:
        {
            "workspace_id": "appworld_8b_0725",
            "experience_id": "dd0b9a452acc4d85a8ebd519976a01ab",
            "source_task_id": task_id,
            "experience_type": "task",
            "environment": "appworld",
            "when_to_use": "When interacting with APIs that require authentication and multiple steps to retrieve data.",
            "content": "Always verify the API documentation for required parameters and response structures before executing code. Missing or incorrect parameters can lead to failed API calls.",
            "score": 0.0,
            "frequency": 0.0,
        }
        """
        self.config = config
        # self.logger = logging.getLogger("ExperienceManager")
        self.logger = logger

        self.main_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.device_embed = 'cuda:0'
        # With one GPU, place the Reranker on cuda:0. Otherwise place it on cuda:1 to distribute load.
        self.device_rerank = 'cuda:1' if torch.cuda.device_count() > 1 else 'cuda:0'
        self.logger.info(f"Placement: Embedder on {self.device_embed}, Reranker on {self.device_rerank}, Storage on {self.main_device}")
        experience_config = config.get('experience', {})
        self.embed_model_name = experience_config.get(
            'embedding_model', 'Alibaba-NLP/gte-Qwen2-1.5B-instruct'
        )
        self.rerank_model_name = experience_config.get(
            'rerank_model', 'BAAI/bge-reranker-v2-m3'
        )
        self.rerank_similarity_threshold = float(
            experience_config.get("retrive_rerank_sim_threshold", 0.70)
        )
        # Vanilla, Trainer-only, and SG-only runs do not need retrieval models.
        # Allocate them only when experience encoding/retrieval is first used.
        self._embed_model = None
        self._rerank_model = None
        self._embed_model_lock = threading.Lock()
        self._rerank_model_lock = threading.Lock()

        # 4. Memory storage.
        self.experiences: List[Dict] = []
        # Tensor (N, D) stores vectors on main_device.
        self.embeddings_tensor: Optional[torch.Tensor] = None
        self.document_embeddings_tensor: Optional[torch.Tensor] = None
        self.total_retrieval_calls = 0
        self.previous_task_scores: Dict[str, float] = {}
        self.selection_revision = 0
        self.dirty_revision = 0
        self.last_saved_revision = -1
        self._last_saved_path: Optional[str] = None
        self.task_experience_index: Dict[str, Set[str]] = defaultdict(set)
        self.last_retrieval_filter_stats = {
            "eligible": 0,
            "negative_score": 0,
        }

        # 5. Maintenance parameters.
        # Utility threshold: prune items whose utility score falls below this value.
        self.prune_threshold = config.get('experience', {}).get('utility_threshold', -2.0)
        self.min_inject_score = config.get('experience', {}).get(
            'min_inject_score',
            0.0,
        )
        self.negative_updates_for_quarantine = config.get('experience', {}).get(
            'negative_updates_for_quarantine',
            2,
        )
        self.max_pool_size = config.get('experience', {}).get('max_pool_size', 5000)
        self.env_type = config.get('env', {}).get('type', 'appworld')
        # Momentum factor for utility update (0.0 to 1.0).
        # Higher means history matters more (slower change).
        self.utility_momentum = config.get('experience', {}).get('utility_momentum', 0.8)
        self.deduplicate_threshold = config.get('experience', {}).get('deduplicate_threshold', 0.8) # Threshold for "Semantically Identical"
        self.reranker_outputs_logits = config.get('experience', {}).get('reranker_outputs_logits', True)

        self.load_path = experience_config.get(
            'load_path',
            experience_config.get('load_path ', None),
        )

        if self.load_path is not None:
            self.load_experience_bank(self.load_path)

        # 6. Experience generator.

        self.generator = ExperienceGenerator(config)

    def _ensure_embed_model(self):
        if self._embed_model is None:
            with self._embed_model_lock:
                if self._embed_model is None:
                    self.logger.info(
                        f"Loading Embedding Model: {self.embed_model_name} on {self.device_embed}"
                    )
                    self._embed_model = SentenceTransformer(
                        self.embed_model_name,
                        device=self.device_embed,
                        model_kwargs={"torch_dtype": torch.bfloat16},
                    )
        return self._embed_model

    def _ensure_rerank_model(self):
        if self._rerank_model is None:
            with self._rerank_model_lock:
                if self._rerank_model is None:
                    self.logger.info(
                        f"Loading Reranking Model: {self.rerank_model_name} on {self.device_rerank}"
                    )
                    self._rerank_model = CrossEncoder(
                        self.rerank_model_name,
                        device=self.device_rerank,
                        trust_remote_code=True,
                        model_kwargs={"torch_dtype": torch.bfloat16},
                    )
        return self._rerank_model

    @property
    def embed_model(self):
        return self._ensure_embed_model()

    @embed_model.setter
    def embed_model(self, value) -> None:
        self._embed_model = value

    @property
    def rerank_model(self):
        return self._ensure_rerank_model()

    @rerank_model.setter
    def rerank_model(self, value) -> None:
        self._rerank_model = value

    def get_embed_model(self):
        """Return the lazily allocated embedder shared by symbolic modules."""
        return self._ensure_embed_model()

    def _mark_selection_dirty(self) -> None:
        self.selection_revision += 1
        self.dirty_revision += 1

    def offload_to_cpu(self):
        if self._rerank_model is not None:
            self._rerank_model = self._rerank_model.to("cpu")
        if self._embed_model is not None:
            self._embed_model = self._embed_model.to("cpu")
        if self.embeddings_tensor is not None:
            self.embeddings_tensor = self.embeddings_tensor.to("cpu")
        if self.document_embeddings_tensor is not None:
            self.document_embeddings_tensor = self.document_embeddings_tensor.to("cpu")

    def reload_to_gpu(self):
        if self._rerank_model is not None:
            self._rerank_model = self._rerank_model.to(self.device_rerank)
        if self._embed_model is not None:
            self._embed_model = self._embed_model.to(self.device_embed)
        if self.embeddings_tensor is not None:
            self.embeddings_tensor = self.embeddings_tensor.to(self.main_device)
        if self.document_embeddings_tensor is not None:
            self.document_embeddings_tensor = self.document_embeddings_tensor.to(self.main_device)

    @staticmethod
    def _document_text(when_to_use: str, content: str) -> str:
        return f"Scenario: {when_to_use}\nGuideline: {content}"

    @staticmethod
    def _embedding_matrices_aligned(
        query_embeddings,
        document_embeddings,
        item_count: int,
    ) -> bool:
        if item_count == 0:
            return query_embeddings is None and document_embeddings is None
        return bool(
            isinstance(query_embeddings, torch.Tensor)
            and isinstance(document_embeddings, torch.Tensor)
            and query_embeddings.dim() == 2
            and document_embeddings.dim() == 2
            and query_embeddings.shape[0] == item_count
            and document_embeddings.shape[0] == item_count
            and query_embeddings.shape[1] > 0
            and query_embeddings.shape[1] == document_embeddings.shape[1]
        )





    def _update_single_embedding(self, idx: int, new_query: str):
        """Update embedding for a single item"""
        with torch.no_grad():
            # Encode on cuda:0
            new_emb = self.embed_model.encode(
                new_query, convert_to_tensor=True, show_progress_bar=False, normalize_embeddings=True
            )
            experience = self.experiences[idx]
            new_document_emb = self.embed_model.encode(
                self._document_text(new_query, experience.get("content", "")),
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            # Assign to tensor on cuda:0
            # Fix: Clone tensor first to avoid "inplace update to inference tensor" error
            # If tensor is inference tensor (from SentenceTransformer), we need to clone it
            if self.embeddings_tensor is not None:
                # Check if it's an inference tensor by trying to clone
                # More efficient: only clone if necessary (when it's inference tensor)
                try:
                    self.embeddings_tensor[idx] = new_emb
                except RuntimeError:
                    # If inplace update fails, clone the entire tensor
                    self.embeddings_tensor = self.embeddings_tensor.clone()
                    self.embeddings_tensor[idx] = new_emb
            if self.document_embeddings_tensor is not None:
                try:
                    self.document_embeddings_tensor[idx] = new_document_emb
                except RuntimeError:
                    self.document_embeddings_tensor = self.document_embeddings_tensor.clone()
                    self.document_embeddings_tensor[idx] = new_document_emb
        self._mark_selection_dirty()



    def _check_duplicate(
        self,
        new_q: str,
        new_c: str,
        *,
        query_embedding: Optional[torch.Tensor] = None,
        document_embedding: Optional[torch.Tensor] = None,
    ) -> Tuple[int, float]:
        """
        [Preserved unchanged] Two-stage vector-similarity duplicate detection.
        Returns: (duplicate_idx, max_sim).
        """
        duplicate_idx = -1
        max_sim = 0.0
        new_combined_text = f"Scenario: {new_q}\nGuideline: {new_c}"

        # --- Two-Stage Deduplication ---
        if self.experiences and self.embeddings_tensor is not None:
            with torch.no_grad():
                # 1. Encode on device_embed (cuda:0)
                q_emb = query_embedding
                if q_emb is None:
                    q_emb = self.embed_model.encode(
                        new_q, convert_to_tensor=True, show_progress_bar=False, normalize_embeddings=True
                    )
                # No transfer needed if main_device is cuda:0

                # query_sims = torch.sum(self.embeddings_tensor * q_emb, dim=1)

                query_sims = F.cosine_similarity(self.embeddings_tensor, q_emb.unsqueeze(0), dim=1)
                k_check = min(5, len(self.experiences))
                _, top_inds = torch.topk(query_sims, k=k_check)
                candidate_indices = top_inds.cpu().numpy()

                # 2. Strict Check (Full Content)
                if len(candidate_indices):
                    new_full_emb = document_embedding
                    if new_full_emb is None:
                        new_full_emb = self.embed_model.encode(
                            new_combined_text, convert_to_tensor=True, show_progress_bar=False, normalize_embeddings=True
                        )
                    if self.document_embeddings_tensor is not None:
                        tensor_indices = torch.as_tensor(
                            candidate_indices,
                            device=self.document_embeddings_tensor.device,
                            dtype=torch.long,
                        )
                        cand_embs = torch.index_select(
                            self.document_embeddings_tensor,
                            0,
                            tensor_indices,
                        )
                    else:
                        candidate_texts = [
                            self._document_text(
                                self.experiences[int(idx)]["when_to_use"],
                                self.experiences[int(idx)]["content"],
                            )
                            for idx in candidate_indices
                        ]
                        cand_embs = self.embed_model.encode(
                            candidate_texts, convert_to_tensor=True, show_progress_bar=False, normalize_embeddings=True
                        )

                    full_sims = F.cosine_similarity(cand_embs, new_full_emb.unsqueeze(0), dim=1)
                    best_sim, best_local_idx = torch.max(full_sims, dim=0)

                    if best_sim.item() > self.deduplicate_threshold:
                        max_sim = best_sim.item()
                        duplicate_idx = candidate_indices[best_local_idx.item()]

        return duplicate_idx, max_sim

    def _encode_candidate_experiences(
        self,
        candidates: List[Dict],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        queries = [candidate["when_to_use"] for candidate in candidates]
        documents = [
            self._document_text(candidate["when_to_use"], candidate["content"])
            for candidate in candidates
        ]
        with torch.no_grad():
            query_embeddings = self.embed_model.encode(
                queries,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            document_embeddings = self.embed_model.encode(
                documents,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
        if query_embeddings.dim() == 1:
            query_embeddings = query_embeddings.unsqueeze(0)
        if document_embeddings.dim() == 1:
            document_embeddings = document_embeddings.unsqueeze(0)
        return query_embeddings, document_embeddings

    def _draft_experience_candidate(
        self,
        task_id: str,
        when_to_use: str,
        content: str,
        confidence: float,
        *,
        target_experience: Optional[Dict] = None,
        duplicate_similarity: Optional[float] = None,
    ) -> Dict:
        """Create a side-effect-free new or replacement proposal."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        candidate = {
            "workspace_id": self.config.get("env", {}).get(
                "workspace_id", f"{self.env_type}_workspace"
            ),
            "experience_id": uuid.uuid4().hex,
            "source_task_id": task_id,
            "experience_type": "task",
            "environment": self.env_type,
            "when_to_use": when_to_use,
            "content": content,
            "score": 0.1,
            "utility_status": "active",
            "negative_update_streak": 0,
            "training_exposure_count": 0,
            "training_utility_update_count": 0,
            "training_positive_update_count": 0,
            "training_negative_update_count": 0,
            "last_training_utility_signal": 0.0,
            "training_retrieval_count": 0,
            "test_retrieval_count": 0,
            "raw_training_emission_count": 0,
            "retrieval_count": 0,
            "frequency": 0.0,
            "confidence": confidence,
            "time_created": timestamp,
            "time_content_modified": timestamp,
            "time_score_modified": timestamp,
            "author": self.config.get("agent", {}).get(
                "model_name", "muse_agent"
            ),
            "metadata": {
                "source": "online_rollout",
                "extra_info": None,
            },
            "candidate_kind": (
                "replacement" if target_experience is not None else "new"
            ),
        }
        if target_experience is not None:
            candidate["target_memory_id"] = target_experience["experience_id"]
            candidate["metadata"].update(
                {
                    "duplicate_similarity": float(
                        duplicate_similarity or 0.0
                    ),
                    "previous_confidence": float(
                        target_experience.get("confidence", 0.0)
                    ),
                    "replacement_source_task_id": task_id,
                }
            )
        return candidate

    def propose_new_experiences(
        self,
        task_id: str,
        results: List[Dict],
        generated_experiences: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """
        [Phase 1: Propose]
        Generate and deduplicate experiences from the current trajectories.
        Return only candidate dictionaries, without directly writing to self.experiences.
        """
        if not self.generator or not generated_experiences or len(results) == 0:
            return []

        try:
            task_query = results[0]["task_query"]
        except Exception:
            task_query = ""
            for msg in results[0].get("trajectory", []):
                if msg.get("role") == "user":
                    task_query = msg.get("content", "")
                    break


        with torch.no_grad():
            query_vec = self.embed_model.encode(
                task_query,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True
            )

        lower_bound = self.config.get("experience", {}).get("sim_lower_bound", 0.45)
        upper_bound = self.config.get("experience", {}).get("sim_upper_bound", 0.85)

        self.logger.info(f"Triggering experience summarization for task {task_id}...")
        new_experiences = generated_experiences



        if not new_experiences: return []

        valid_new_experiences = [
            exp
            for exp in new_experiences
            if isinstance(exp.get('when_to_use'), str)
            and isinstance(exp.get('content'), str)
        ]
        if not valid_new_experiences:
            return []
        candidate_query_embeddings, candidate_document_embeddings = (
            self._encode_candidate_experiences(valid_new_experiences)
        )

        candidates = []
        replacement_positions: Dict[str, int] = {}

        for candidate_index, exp in enumerate(valid_new_experiences):
            new_q = exp['when_to_use']
            new_c = exp['content']
            if not isinstance(new_q, str) or not isinstance(new_c, str):
                self.logger.warning(
                    f"[Propose] Rejected malformed experience fields: "
                    f"when_to_use_type={type(new_q).__name__}, "
                    f"content_type={type(new_c).__name__}, "
                    f"exp={str(exp)[:500]}"
                )
                continue
            new_conf = float(exp.get('confidence', 0.5))

            # =================================================================
            # Pre-commit guard: source-task similarity validation (Goldilocks Check).
            # =================================================================
            if query_vec is not None:
                with torch.no_grad():
                    exp_vec = candidate_query_embeddings[candidate_index]
                    # Compute cosine similarity between when_to_use and the original task query.
                    self.logger.info(f"[GoldilocksShape] query_vec={tuple(query_vec.shape)}, exp_vec={tuple(exp_vec.shape)}")
                    # sim = F.cosine_similarity(query_vec.unsqueeze(0), exp_vec.unsqueeze(0)).item()
                    query_vec = query_vec.reshape(-1)
                    exp_vec = exp_vec.reshape(-1)
                    sim = F.cosine_similarity(query_vec, exp_vec, dim=0).item()

                if not (lower_bound <= sim <= upper_bound):
                    reason = "Too Specific (Overfitted)" if sim > upper_bound else "Too Vague (Hallucination/Platitude)"
                    self.logger.warning(f"🚫 [Propose] Rejected [{reason}, Sim: {sim:.3f}]: {new_q[:50]}...")
                    continue # Reject this experience when the guard triggers.
                else:
                    self.logger.info(f"✅ [Propose] Passed Goldilocks Check (Sim: {sim:.3f}): {new_q[:50]}...")

            # 1. Strict two-stage duplicate detection.
            duplicate_idx, max_sim = self._check_duplicate(
                new_q,
                new_c,
                query_embedding=candidate_query_embeddings[candidate_index],
                document_embedding=candidate_document_embeddings[candidate_index],
            )

            if duplicate_idx == -1:
                # 2A. Package new experience as a candidate with a higher initial score, pending commit validation.
                cand = self._draft_experience_candidate(
                    task_id,
                    new_q,
                    new_c,
                    new_conf,
                )
                candidates.append(cand)
                self.logger.info(f"[Propose] Candidate drafted: {new_q[:40]}... {new_c[:40]}... (Conf={new_conf:.2f})")
            else:
                # 2B. Duplicate experiences also require old-vs-new Static A/B validation, with no bypass edits.
                old_mem = self.experiences[duplicate_idx]
                normalized_old = " ".join(
                    (
                        f"{old_mem.get('when_to_use', '')} "
                        f"{old_mem.get('content', '')}"
                    ).lower().split()
                )
                normalized_new = " ".join(
                    f"{new_q} {new_c}".lower().split()
                )
                if normalized_new == normalized_old:
                    self.logger.info(
                        f"[Propose] Exact duplicate skipped without utility "
                        f"boost: {old_mem['experience_id']}"
                    )
                    continue

                cand = self._draft_experience_candidate(
                    task_id,
                    new_q,
                    new_c,
                    new_conf,
                    target_experience=old_mem,
                    duplicate_similarity=max_sim,
                )
                target_id = str(old_mem["experience_id"])
                existing_position = replacement_positions.get(target_id)
                if existing_position is None:
                    replacement_positions[target_id] = len(candidates)
                    candidates.append(cand)
                elif new_conf > float(
                    candidates[existing_position].get("confidence", 0.0)
                ):
                    candidates[existing_position] = cand
                self.logger.info(
                    f"[Propose] Replacement candidate drafted for "
                    f"{target_id} (Sim={max_sim:.2f}, Conf={new_conf:.2f})."
                )

        return candidates

    def commit_experience(self, exp_item: Dict, initial_score: Optional[float] = None):
        """
        [Phase 2: Commit]
        Commit to the global memory store and index after validation succeeds.
        Accept initial_score, typically computed from A/B-test CNA.
        """
        if is_synthetic_content(exp_item) and not constraint_audit_passed(exp_item):
            raise ValueError("Synthetic experience requires a current passing constraint audit")
        target_experience_id = exp_item.get("target_memory_id")
        if (
            exp_item.get("candidate_kind") == "replacement"
            and target_experience_id
        ):
            target_index = next(
                (
                    index
                    for index, experience in enumerate(self.experiences)
                    if str(experience.get("experience_id"))
                    == str(target_experience_id)
                ),
                None,
            )
            if target_index is None:
                raise KeyError(
                    "replacement target experience not found: "
                    f"{target_experience_id}"
                )

            current = self.experiences[target_index]
            new_when_to_use = exp_item["when_to_use"]
            new_content = exp_item["content"]
            with torch.no_grad():
                new_query_embedding = self.embed_model.encode(
                    new_when_to_use,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
                new_document_embedding = self.embed_model.encode(
                    self._document_text(new_when_to_use, new_content),
                    convert_to_tensor=True,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
            new_query_embedding = new_query_embedding.reshape(-1).to(
                self.main_device
            )
            new_document_embedding = new_document_embedding.reshape(-1).to(
                self.main_device
            )

            if self._embedding_matrices_aligned(
                self.embeddings_tensor,
                self.document_embeddings_tensor,
                len(self.experiences),
            ):
                staged_query_embeddings = self.embeddings_tensor.clone()
                staged_document_embeddings = (
                    self.document_embeddings_tensor.clone()
                )
                staged_query_embeddings[target_index] = new_query_embedding
                staged_document_embeddings[target_index] = (
                    new_document_embedding
                )
            else:
                staged_experiences = list(self.experiences)
                staged_experiences[target_index] = {
                    **current,
                    "when_to_use": new_when_to_use,
                    "content": new_content,
                }
                with torch.no_grad():
                    staged_query_embeddings = self.embed_model.encode(
                        [item["when_to_use"] for item in staged_experiences],
                        convert_to_tensor=True,
                        show_progress_bar=False,
                        normalize_embeddings=True,
                    )
                    staged_document_embeddings = self.embed_model.encode(
                        [
                            self._document_text(
                                item["when_to_use"], item.get("content", "")
                            )
                            for item in staged_experiences
                        ],
                        convert_to_tensor=True,
                        show_progress_bar=False,
                        normalize_embeddings=True,
                    )
                if staged_query_embeddings.dim() == 1:
                    staged_query_embeddings = staged_query_embeddings.unsqueeze(0)
                if staged_document_embeddings.dim() == 1:
                    staged_document_embeddings = (
                        staged_document_embeddings.unsqueeze(0)
                    )
                staged_query_embeddings = staged_query_embeddings.to(
                    self.main_device
                )
                staged_document_embeddings = staged_document_embeddings.to(
                    self.main_device
                )

            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            metadata = copy.deepcopy(current.get("metadata") or {})
            original_metadata_source = metadata.get("source")
            replacement_history = list(
                metadata.get("replacement_history") or []
            )
            replacement_history.append(
                {
                    "when_to_use": current.get("when_to_use"),
                    "content": current.get("content"),
                    "confidence": current.get("confidence"),
                    "score": current.get("score"),
                    "replaced_at": timestamp,
                    "replacement_source_task_id": exp_item.get(
                        "source_task_id"
                    ),
                }
            )
            metadata.update(copy.deepcopy(exp_item.get("metadata") or {}))
            if original_metadata_source is not None:
                metadata["source"] = original_metadata_source
            metadata["replacement_history"] = replacement_history[-20:]

            replacement = copy.deepcopy(current)
            replacement.update(
                {
                    "when_to_use": new_when_to_use,
                    "content": new_content,
                    "confidence": float(exp_item.get("confidence", 0.5)),
                    "author": exp_item.get("author", current.get("author")),
                    "metadata": metadata,
                    "utility_status": "active",
                    "negative_update_streak": 0,
                    "time_content_modified": timestamp,
                    "time_score_modified": timestamp,
                }
            )
            if "created_at_evolve_iteration" in exp_item:
                replacement["created_at_evolve_iteration"] = exp_item[
                    "created_at_evolve_iteration"
                ]
            if initial_score is not None:
                replacement["score"] = initial_score

            # Everything that can fail is staged above. Publish the record and
            # both embedding views together without mutating the proposal.
            self.experiences[target_index] = replacement
            self.embeddings_tensor = staged_query_embeddings
            self.document_embeddings_tensor = staged_document_embeddings
            self._mark_selection_dirty()
            self.logger.info(
                f"✅ [Committed] Experience Replaced | Stable ID: "
                f"{replacement['experience_id']} | Init Score: "
                f"{replacement['score']:.2f} | "
                f"{replacement['when_to_use'][:30]}..."
            )
            return replacement

        # Apply the derived initial score.
        if initial_score is not None:
            exp_item['score'] = initial_score

        self._batch_add([exp_item])

        # Ensure the index exists and update it.
        tid = exp_item['source_task_id']
        if tid not in self.task_experience_index:
            self.task_experience_index[tid] = set()
        self.task_experience_index[tid].add(exp_item['experience_id'])

        self.logger.info(f"✅ [Committed] Experience Added | Init Score: {exp_item['score']:.2f} | {exp_item['when_to_use'][:30]}...")



    def _batch_add(self, items: List[Dict]):
        """Internal batch add with explicit device handling"""
        for item in items:
            item.setdefault("utility_status", "active")
            item.setdefault("negative_update_streak", 0)
            item.setdefault("training_exposure_count", 0)
            item.setdefault("training_utility_update_count", 0)
            item.setdefault("training_positive_update_count", 0)
            item.setdefault("training_negative_update_count", 0)
            item.setdefault("last_training_utility_signal", 0.0)
            item.setdefault("training_retrieval_count", 0)
            item.setdefault("test_retrieval_count", 0)
            item.setdefault("raw_training_emission_count", 0)
            item.setdefault("retrieval_count", 0)
            item.setdefault("frequency", 0.0)
        queries = [item['when_to_use'] for item in items]
        documents = [
            self._document_text(item['when_to_use'], item['content'])
            for item in items
        ]

        with torch.no_grad():
            # encode runs on device_embed (cuda:0)
            new_embs = self.embed_model.encode(
                queries,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True
            )
            new_document_embs = self.embed_model.encode(
                documents,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )

        new_embs = new_embs.to(self.main_device)
        new_document_embs = new_document_embs.to(self.main_device)

        self.experiences.extend(items)

        if new_embs.dim() == 1:
            new_embs = new_embs.unsqueeze(0)
        if new_document_embs.dim() == 1:
            new_document_embs = new_document_embs.unsqueeze(0)

        if self.embeddings_tensor is None:
            self.embeddings_tensor = new_embs
        else:
            self.embeddings_tensor = torch.cat([self.embeddings_tensor, new_embs], dim=0)
        if self.document_embeddings_tensor is None:
            self.document_embeddings_tensor = new_document_embs
        else:
            self.document_embeddings_tensor = torch.cat(
                [self.document_embeddings_tensor, new_document_embs],
                dim=0,
            )
        if items:
            self._mark_selection_dirty()

    def _rebuild_index(self):
        """Rebuild the full index, fixing stale tensors when the list is empty."""
        # [Fix] Clear the index first.
        self.task_experience_index.clear()

        # [Fix] Set the tensor to None when memory is empty to prevent stale vectors.
        if not self.experiences:
            self.embeddings_tensor = None
            self.document_embeddings_tensor = None
            self.logger.info(f"Experience is empty. Index cleared.")
            return

        queries = [m['when_to_use'] for m in self.experiences]
        documents = [
            self._document_text(m['when_to_use'], m.get('content', ''))
            for m in self.experiences
        ]
        self.logger.info(f"Re-building index for {len(queries)} items...")

        with torch.no_grad():
            self.embeddings_tensor = self.embed_model.encode(
                queries,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
                batch_size=32
            ).to(self.main_device)
            self.document_embeddings_tensor = self.embed_model.encode(
                documents,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
                batch_size=32,
            ).to(self.main_device)
        if self.embeddings_tensor.dim() == 1:
            self.embeddings_tensor = self.embeddings_tensor.unsqueeze(0)
        if self.document_embeddings_tensor.dim() == 1:
            self.document_embeddings_tensor = self.document_embeddings_tensor.unsqueeze(0)

        # Rebuild Task Index
        for experience in self.experiences:
            tid = experience.get('source_task_id')
            mid = experience.get('experience_id')
            if tid and mid:
                self.task_experience_index[tid].add(mid)

    def encode_query(self, query: str) -> torch.Tensor:
        """Encode one normalized query for reuse across symbolic indices."""
        with torch.no_grad():
            return self.embed_model.encode(
                query,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )

    def retrieve(
        self,
        current_query: str,
        top_k: int = 3,
        rough_k: int = 20,
        *,
        query_embedding: Optional[torch.Tensor] = None,
        candidate_filter: Optional[Callable[[Dict], bool]] = None,
    ) -> List[Dict]:
        """
        [Retrieval Flow] Explicit Device Management
        """
        self.last_synthetic_guard_trace = []
        if not self.experiences or self.embeddings_tensor is None:
            return []

        eligible_indices, filtered_count = eligible_experience_indices(
            self.experiences,
            self.min_inject_score,
        )
        retained = []
        for index in eligible_indices:
            experience = self.experiences[index]
            if is_synthetic_content(experience) and not constraint_audit_passed(experience):
                self.last_synthetic_guard_trace.append({
                    "experience_id": experience.get("experience_id"),
                    "stage": "constraint_audit", "passed": False,
                    "reason": "missing_failed_or_stale_audit",
                })
            else:
                retained.append(index)
        eligible_indices = retained
        provenance_filtered = []
        if candidate_filter is not None:
            filtered_indices = []
            retained_indices = []
            for index in eligible_indices:
                if candidate_filter(self.experiences[index]):
                    retained_indices.append(index)
                else:
                    filtered_indices.append(index)
            provenance_filtered = [
                self.experiences[index] for index in filtered_indices
            ]
            eligible_indices = retained_indices
        self.last_retrieval_filter_stats = {
            "eligible": len(eligible_indices),
            "negative_score": filtered_count,
            "provenance_filtered": len(provenance_filtered),
        }
        if not eligible_indices:
            return []

        # self.total_retrieval_calls += 1

        # --- Stage 1: Coarse Retrieval (Embedding on cuda:0) ---
        with torch.no_grad():
            # 1. Encode query on device_embed (cuda:0)
            query_vec = (
                query_embedding
                if query_embedding is not None
                else self.encode_query(current_query)
            ).to(self.embeddings_tensor.device)
            # query_vec and embeddings_tensor are already on cuda:0.

            # 2. Similarity
            # scores = torch.sum(self.embeddings_tensor * query_vec, dim=1)
            if len(eligible_indices) == len(self.experiences):
                eligible_embeddings = self.embeddings_tensor
            else:
                eligible_tensor_indices = torch.tensor(
                    eligible_indices,
                    device=self.main_device,
                )
                eligible_embeddings = torch.index_select(
                    self.embeddings_tensor,
                    0,
                    eligible_tensor_indices,
                )
            scores = F.cosine_similarity(
                eligible_embeddings,
                query_vec.unsqueeze(0),
                dim=1,
            ).float()

            # 3. TopK
            curr_rough_k = min(rough_k, len(eligible_indices))
            top_scores, top_local_indices = torch.topk(
                scores,
                k=curr_rough_k,
            )
            top_local_indices = top_local_indices.cpu().numpy()
            top_indices = [
                eligible_indices[int(local_index)]
                for local_index in top_local_indices
            ]
            coarse_scores_by_index = {
                int(index): float(score)
                for index, score in zip(
                    top_indices,
                    top_scores.detach().cpu().float().tolist(),
                )
            }

        # Guard synthetic scenarios before full-document ranking and top-k allocation.
        synthetic_indices = [index for index in top_indices
                             if is_synthetic_content(self.experiences[index])]
        applicability = {}
        if synthetic_indices:
            threshold = float(self.config.get("experience", {}).get(
                "synthetic_applicability_threshold", 0.7))
            try:
                probabilities = self.rerank_model.predict(
                    [[current_query, self.experiences[index].get("when_to_use", "")]
                     for index in synthetic_indices],
                    prompt=APPLICABILITY_PROMPT,
                    activation_fn=torch.nn.Sigmoid(),
                    batch_size=8, show_progress_bar=False, convert_to_tensor=True,
                )
                probabilities = torch.as_tensor(probabilities).detach().cpu().float().reshape(-1)
                if len(probabilities) != len(synthetic_indices):
                    raise ValueError("Synthetic applicability output count mismatch")
                for index, value in zip(synthetic_indices, probabilities.tolist()):
                    if not np.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError("Invalid synthetic applicability probability")
                    applicability[index] = value
            except Exception as exc:
                applicability = {}
                self.logger.warning(f"Synthetic applicability failed; withholding synthetic candidates: {exc}")
            for index in synthetic_indices:
                score = applicability.get(index)
                self.last_synthetic_guard_trace.append({
                    "experience_id": self.experiences[index].get("experience_id"),
                    "stage": "applicability", "score": score, "threshold": threshold,
                    "passed": score is not None and score >= threshold,
                    "reason": "scenario_check" if score is not None else "scoring_error",
                })
            top_indices = [index for index in top_indices if index not in synthetic_indices
                           or (index in applicability and applicability[index] >= threshold)]

        # --- Stage 2: Refine (Reranking on cuda:1) ---
        candidate_pairs = []
        candidate_indices = []

        for idx in top_indices:
            experience = self.experiences[idx]
            wrapped_query = f"Task to solve: {current_query}"
            # full_doc_context = f"Scenario: {experience['when_to_use']}\nGuideline: {experience['content']}"
            # wrapped_doc = f"Helpful coding rule for this task:\nScenario: {experience['when_to_use']}\nGuideline: {experience['content']}"
            wrapped_doc = build_experience_rerank_document(experience)
            # candidate_pairs.append([current_query, full_doc_context])
            candidate_pairs.append([wrapped_query, wrapped_doc])
            candidate_indices.append(idx)

        if candidate_pairs:
            # Predict will execute on device_rerank (cuda:1)
            try:
                rerank_scores = self.rerank_model.predict(
                        candidate_pairs,
                        batch_size=8,
                        show_progress_bar=False,
                        convert_to_tensor=True
                    )
            except Exception as e:
                debug_payload = {
                    "error": repr(e),
                    "current_query": current_query,
                    "candidate_pairs": candidate_pairs,
                    "candidate_indices": [int(i) for i in candidate_indices],
                    "candidate_experiences": [
                        {
                            "index": int(i),
                            "experience_id": self.experiences[int(i)].get("experience_id"),
                            "source_task_id": self.experiences[int(i)].get("source_task_id"),
                            "when_to_use": self.experiences[int(i)].get("when_to_use"),
                            "content": self.experiences[int(i)].get("content"),
                            "utility": self.experiences[int(i)].get("utility"),
                            "frequency": self.experiences[int(i)].get("frequency"),
                            "retrieval_count": self.experiences[int(i)].get("retrieval_count"),
                        }
                        for i in candidate_indices
                    ],
                }

                debug_path = Path("DebugLogs") / f"rerank_crash_{int(time.time())}.json"
                debug_path.parent.mkdir(parents=True, exist_ok=True)

                with open(debug_path, "w", encoding="utf-8") as f:
                    json.dump(debug_payload, f, ensure_ascii=False, indent=2)

                self.logger.error(
                    f"[RerankCrash] Dumped reranker input to {debug_path}. "
                    f"query={repr(current_query)[:300]}, "
                    f"num_pairs={len(candidate_pairs)}",
                    exc_info=True
                )
                raise

            # =================================================================
            # [Compatibility normalization] Rely on explicit configuration instead of probing batch data.
            # =================================================================
            if self.reranker_outputs_logits:
                if isinstance(rerank_scores, torch.Tensor):
                    rerank_scores = torch.sigmoid(rerank_scores)
                else:
                    rerank_scores = np.clip(rerank_scores, -100, 100) # Prevent exp overflow.
                    rerank_scores = 1.0 / (1.0 + np.exp(-rerank_scores))
            # =================================================================

            # rerank_scores is on cuda:1, need to bring back or process
            # Let's keep calculation on GPU as much as possible

            curr_top_k = min(top_k, len(candidate_pairs))

            # Sort logic
            if isinstance(rerank_scores, torch.Tensor):
                sorted_vals, top_inds_local = torch.topk(rerank_scores, k=curr_top_k)
                sorted_indices = top_inds_local.cpu().numpy()
                sorted_scores = sorted_vals.cpu().float().numpy()
            else:
                sorted_indices = np.argsort(rerank_scores)[-curr_top_k:][::-1]
                sorted_scores = rerank_scores[sorted_indices]

            # =================================================================
            # [DEBUG LOGGING] Write details of Reranker Top-K evaluations to JSONL.
            # =================================================================
            debug_candidates = []
            for i, r_idx in enumerate(sorted_indices):
                original_idx = candidate_indices[r_idx]
                experience_item = self.experiences[original_idx]
                # Convert numpy float32 to native Python float to avoid json.dumps errors.
                score_val = float(sorted_scores[i])

                debug_candidates.append({
                    "rank": i + 1,
                    "rerank_score": round(score_val, 4),
                    "experience_id": experience_item.get("experience_id", "unknown"),
                    "when_to_use": experience_item['when_to_use'],
                    "content": experience_item['content']
                })

            debug_record = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "task_query": current_query,
                "candidates": debug_candidates
            }

            # Per-query append I/O is prohibitively expensive in rollout hot paths.
            # Keep the diagnostic opt-in; structured Engine artifacts remain enabled.
            if self.config.get("experience", {}).get("write_retrieval_debug", False):
                log_dir = self.config.get('env', {}).get('workspace_id', '.')
                os.makedirs(log_dir, exist_ok=True)
                log_path = os.path.join(log_dir, "retrieval_rerank_debug.jsonl")
                try:
                    with open(log_path, "a+", encoding="utf-8") as f:
                        f.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                except Exception as e:
                    self.logger.warning(f"Failed to write retrieve debug log: {e}")

            # self.logger.debug(f"Rerank top-{curr_top_k} scores: {[round(s, 4) for s in sorted_scores]}")
            # =================================================================

            results = []
            RERANK_THRESHOLD = float(
                self.config.get("experience", {}).get(
                    "retrive_rerank_sim_threshold",
                    getattr(self, "rerank_similarity_threshold", 0.70),
                )
            )
            for i, r_idx in enumerate(sorted_indices):
                score = sorted_scores[i]

                # Prefer quality: discard all remaining experiences if even the threshold is not met.
                if score < RERANK_THRESHOLD:
                    break
                original_idx = candidate_indices[r_idx]
                # experience_item = self.experiences[original_idx]

                # # Update Stats
                # experience_item['retrieval_count'] += 1
                # experience_item['frequency'] = experience_item['retrieval_count'] / (self.total_retrieval_calls + 1e-6)

                experience_item = self.experiences[original_idx].copy()
                experience_item["_retrieval"] = {
                    "coarse_embedding_score": coarse_scores_by_index.get(
                        int(original_idx), 0.0
                    ),
                    "rerank_score": float(score),
                    "rerank_threshold": float(RERANK_THRESHOLD),
                }
                if original_idx in applicability:
                    experience_item["_retrieval"].update({
                        "synthetic_applicability_score": applicability[original_idx],
                        "synthetic_applicability_threshold": threshold,
                        "synthetic_constraint_audit": "passed",
                    })
                results.append(experience_item)
                if len(results) >= curr_top_k:
                    break

            return results

        return []



    def record_dynamic_retrievals(
        self,
        emitted_by_tid,
        *,
        scope: str,
        raw_emitted_by_tid=None,
    ) -> int:
        updated = record_dynamic_experience_retrievals(
            self.experiences,
            emitted_by_tid,
            scope=scope,
            raw_emitted_by_tid=raw_emitted_by_tid,
        )
        self.total_retrieval_calls = recompute_experience_frequencies(
            self.experiences
        )
        if updated:
            self._mark_selection_dirty()
        return updated


    def update_stats_from_signal(
        self,
        experience_ids: List[str],
        utility_signal: float,
    ) -> int:
        """Increment utility from a task-relative dynamic training signal."""
        if not experience_ids:
            return 0

        safe_signal = max(-1.0, min(1.0, float(utility_signal)))
        step_size = 1.0 - max(0.0, min(1.0, float(self.utility_momentum)))
        experience_ids_set = set(experience_ids)
        updated_count = 0
        for experience in self.experiences:
            if experience.get("experience_id") not in experience_ids_set:
                continue

            old_score = float(experience.get("score", 0.0))
            new_score = max(-1.0, min(1.0, old_score + step_size * safe_signal))
            experience["score"] = new_score
            experience["training_exposure_count"] = (
                int(experience.get("training_exposure_count", 0)) + 1
            )
            experience["training_utility_update_count"] = (
                int(experience.get("training_utility_update_count", 0)) + 1
            )
            if safe_signal > 0:
                experience["training_positive_update_count"] = (
                    int(experience.get("training_positive_update_count", 0)) + 1
                )
            elif safe_signal < 0:
                experience["training_negative_update_count"] = (
                    int(experience.get("training_negative_update_count", 0)) + 1
                )
            experience["last_training_utility_signal"] = safe_signal
            utility_status, negative_streak = next_utility_lifecycle_state(
                experience,
                updated_score=new_score,
                utility_threshold=self.prune_threshold,
                negative_updates_for_quarantine=(
                    self.negative_updates_for_quarantine
                ),
                utility_signal=safe_signal,
            )
            experience["utility_status"] = utility_status
            experience["negative_update_streak"] = negative_streak
            experience["time_score_modified"] = time.strftime("%Y-%m-%d %H:%M:%S")
            updated_count += 1
        if updated_count:
            self._mark_selection_dirty()
        return updated_count

    # def prune_experiences(self):
    #     """[Delete] Remove toxic experiences based on Score and Frequency"""
    #     if not self.experiences: return
    #     initial_len = len(self.experiences)

    #     keep_indices = []
    #     for i, experience in enumerate(self.experiences):
    #         experience['frequency'] = experience['retrieval_count'] / (self.total_retrieval_calls + 1e-5)


    #         if experience['score'] < self.prune_threshold and experience['retrieval_count'] > 5:
    #             continue
    #         keep_indices.append(i)

    #     if len(keep_indices) == initial_len: return

    #     self.logger.info(f"Pruning: {initial_len} -> {len(keep_indices)} items")
    #     self.experiences = [self.experiences[i] for i in keep_indices]

    #     # Rebuild Tensor
    #     if self.embeddings_tensor is not None:
    #         indices = torch.tensor(keep_indices, device=self.main_device)
    #         self.embeddings_tensor = torch.index_select(self.embeddings_tensor, 0, indices)

    def prune_experiences(self):
        """
        [Delete] Pruning logic to maintain experience bank health and size constraints.

        Strategy:
        1. 'Toxic' Pruning: Remove experiences with very low utility (Score < Threshold) regardless of size.
        2. Size Constraint: If len > max_pool_size, keep top-k items based on a composite score.
        """
        if not self.experiences: return
        initial_len = len(self.experiences)

        # --- Step 1: Calculate Pruning Scores & Filter Toxic Items ---
        valid_indices = []
        scores = [] # Store tuple (index, composite_score)
        for i, experience in enumerate(self.experiences):
            # Hard Filter: delete confirmed/legacy harmful experiences.
            # A first streaming negative update remains in probation.
            if should_prune_experience(
                experience,
                prune_threshold=self.prune_threshold,
            ):
                continue

            # Calculate Composite Score for ranking
            # We value Utility (score) more than Frequency, but Frequency acts as a tie-breaker
            # Normalization might be needed if scales differ vastly, but here roughly:
            # Score: [-1, 1], Freq: [0, 1]
            composite_score = experience['score'] + (experience['frequency'] * 0.5)

            valid_indices.append(i)
            scores.append((i, composite_score))

        # --- Step 2: Enforce Max Pool Size ---
        # If valid items still exceed max_pool_size, sort and keep top-K
        if len(valid_indices) > self.max_pool_size:
            # Sort by composite_score DESC
            scores.sort(key=lambda x: x[1], reverse=True)

            # Keep top max_pool_size
            keep_list = scores[:self.max_pool_size]
            final_indices = [x[0] for x in keep_list]

            final_indices.sort()
        else:
            final_indices = valid_indices

        # --- Step 3: Apply Changes ---
        if len(final_indices) == initial_len:
            return

        self.logger.info(f"Pruning: {initial_len} -> {len(final_indices)} items (Max: {self.max_pool_size})")

        # [Fix] Reset completely if pruning leaves an empty store.
        if not final_indices:
            self.experiences = []
            self.embeddings_tensor = None
            self.document_embeddings_tensor = None
            self.task_experience_index.clear()
            self.total_retrieval_calls = 0
            self._mark_selection_dirty()
            return

        # Update List
        self.experiences = [self.experiences[i] for i in final_indices]
        self.total_retrieval_calls = recompute_experience_frequencies(self.experiences)

        # Update Tensor
        if self.embeddings_tensor is not None:
            indices_tensor = torch.tensor(final_indices, device=self.main_device)
            self.embeddings_tensor = torch.index_select(self.embeddings_tensor, 0, indices_tensor)
        if self.document_embeddings_tensor is not None:
            indices_tensor = torch.tensor(final_indices, device=self.main_device)
            self.document_embeddings_tensor = torch.index_select(
                self.document_embeddings_tensor,
                0,
                indices_tensor,
            )

        # update task_experience_index
        self.task_experience_index.clear()
        for experience in self.experiences:
            tid = experience.get('metadata', {}).get('source_task_id') or experience.get('source_task_id')
            mid = experience.get('experience_id')
            if tid and mid:
                self.task_experience_index[tid].add(mid)
        self._mark_selection_dirty()

    def deprecate_task_experiences(self, mastered_task_ids: List[str], decay_factor: float = 0.5, penalty: float = 0.5):
        """
        [Pruning - Soft Decay]
        For mastered tasks, reduce the utility of associated experiences instead of deleting them directly.
        This retains transferable experiences that help other tasks,
        while redundant experiences are eventually removed by prune_experiences.

        Args:
            mastered_task_ids: List of internalized task IDs.
            decay_factor: Decay multiplier (e.g. 0.5 halves the score).
            penalty: Additional score deduction (e.g. -1.0).
        """
        if not self.experiences: return

        target_experience_ids = set()

        # 1. Find target IDs.
        for tid in mastered_task_ids:
            if tid in self.task_experience_index:
                target_experience_ids.update(self.task_experience_index[tid])

        if not target_experience_ids:
            return

        affected_count = 0

        # 2. Apply soft score decay.
        for experience in self.experiences:
            if experience['experience_id'] in target_experience_ids:
                # Strategy A: multiplicative decay for positive scores.
                # Strategy B: subtractive penalty for any score.

                # Combined strategy: decay first, then penalize to accelerate removal.
                old_score = experience['score']

                # Discount positive scores and make negative scores more negative.
                if old_score > 0:
                    new_score = old_score * decay_factor - penalty
                else:
                    new_score = old_score - penalty

                experience['score'] = new_score
                experience['time_score_modified'] = time.strftime("%Y-%m-%d %H:%M:%S")
                affected_count += 1

        if affected_count:
            self._mark_selection_dirty()

        self.logger.info(f"📉 [Pruning] Down-weighted {affected_count} experiences from {len(mastered_task_ids)} mastered tasks.")

    def save(self, save_dir: str):
        """[Save] Persist state"""
        # os.makedirs(save_dir, exist_ok=True)
        save_dir:Path = Path(save_dir)
        save_key = str(save_dir.resolve())
        if (
            self.last_saved_revision == self.dirty_revision
            and self._last_saved_path == save_key
        ):
            return False
        save_dir.mkdir(parents=True, exist_ok=True)

        # json_path = os.path.join(save_dir, 'experience_bank.json')
        # emb_path = os.path.join(save_dir, 'experience_embeddings.pt')
        # meta_path = os.path.join(save_dir, 'experience_metadata.json')
        json_path = save_dir / "experience_bank.json"
        emb_path = save_dir / "experience_embeddings.pt"
        document_emb_path = save_dir / "experience_document_embeddings.pt"
        meta_path = save_dir / "experienmce_meta.json"

        if not self.experiences:
            self.embeddings_tensor = None
            self.document_embeddings_tensor = None
            for stale_path in (emb_path, document_emb_path):
                if stale_path.exists():
                    stale_path.unlink()
        elif not self._embedding_matrices_aligned(
            self.embeddings_tensor,
            self.document_embeddings_tensor,
            len(self.experiences),
        ):
            self.logger.warning(
                f"Experience embedding cache is misaligned before save; rebuilding."
            )
            self._rebuild_index()

        # 1. Save Memories
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.experiences, f, indent=4, ensure_ascii=False)

        # 2. Save Tensor
        if self.embeddings_tensor is not None:
            torch.save(self.embeddings_tensor, emb_path)
        if self.document_embeddings_tensor is not None:
            torch.save(self.document_embeddings_tensor, document_emb_path)

        # 3. Save Global Stats (Total Calls)
        self.total_retrieval_calls = recompute_experience_frequencies(self.experiences)
        with open(meta_path, 'w') as f:
            json.dump(
                {
                    "total_retrieval_calls": self.total_retrieval_calls,
                    "previous_task_scores": self.previous_task_scores,
                },
                f,
                indent=2,
            )

        self.logger.info(f"Saved {len(self.experiences)} experiences to {save_dir}")
        self.last_saved_revision = self.dirty_revision
        self._last_saved_path = save_key
        return True

    def load_experience_bank(self, load_dir: str):
        """[Load] Restore state"""
        if not hasattr(self, "task_experience_index"):
            self.task_experience_index = defaultdict(set)
        save_dir = Path(load_dir)
        json_path = save_dir / "experience_bank.json"
        emb_path = save_dir / "experience_embeddings.pt"
        document_emb_path = save_dir / "experience_document_embeddings.pt"
        meta_path = save_dir / "experienmce_meta.json"
        if not json_path.exists():
            json_path = save_dir / "experience_bank.json"
            emb_path = save_dir / "experience_embeddings.pt"
            document_emb_path = save_dir / "experience_document_embeddings.pt"
            meta_path = save_dir / "experience_metadata.json"

        if not json_path.exists():
            return

        self.logger.info(f"Loading experience bank from {json_path}...")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.experiences = json.load(f)

        # Load Tensor
        self.embeddings_tensor = None
        self.document_embeddings_tensor = None
        if emb_path.exists():
            try:
                self.embeddings_tensor = torch.load(emb_path, map_location=self.main_device)
            except: self.embeddings_tensor = None

        if document_emb_path.exists():
            try:
                self.document_embeddings_tensor = torch.load(
                    document_emb_path,
                    map_location=self.main_device,
                )
            except Exception:
                self.document_embeddings_tensor = None

        if not self.experiences:
            self.embeddings_tensor = None
            self.document_embeddings_tensor = None
            self.task_experience_index.clear()
        elif not self._embedding_matrices_aligned(
            self.embeddings_tensor,
            self.document_embeddings_tensor,
            len(self.experiences),
        ):
            self.logger.warning(
                f"Loaded Experience embedding cache is missing or misaligned; rebuilding."
            )
            self._rebuild_index()
        else:
            self.task_experience_index.clear()
            for experience in self.experiences:
                task_id = experience.get("source_task_id")
                experience_id = experience.get("experience_id")
                if task_id and experience_id:
                    self.task_experience_index[task_id].add(experience_id)

        # Load Global Stats
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                meta = json.load(f)
                self.total_retrieval_calls = meta.get("total_retrieval_calls", 0)
                self.previous_task_scores = {
                    str(task_id): float(score)
                    for task_id, score in (
                        meta.get("previous_task_scores", {}) or {}
                    ).items()
                }
        self.total_retrieval_calls = recompute_experience_frequencies(self.experiences)
        self._mark_selection_dirty()
