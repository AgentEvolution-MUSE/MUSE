import ast
import builtins
from typing import Dict, List
import hashlib
import re
from collections import defaultdict
from loguru import logger
from muse.legacy.schema.trajectory import Sample
from muse.model_weight_trainer.sample_cloning import clone_result_with_zero_loss
from muse.model_weight_trainer.sample_integrity import is_training_sample_valid

TRAJECTORY_FINGERPRINT_FIELD = "_trajectory_semantic_fingerprint"

class CodeCanonicalizer(ast.NodeTransformer):
    def __init__(self):
        self.var_map = {}
        self.var_counter = 0
        # Retrieve Python built-in names to avoid renaming print, len, range, etc.
        self.builtins = set(dir(builtins))
        # Preserve AppWorld-specific global objects
        self.builtins.update(['apis', 'env'])

    def visit_Name(self, node):
        # Skip built-ins and predefined global objects
        if node.id in self.builtins:
            return node

        # Variable-name normalization mapping (e.g., passwords -> v_0, my_pass -> v_0)
        if node.id not in self.var_map:
            self.var_map[node.id] = f"v_{self.var_counter}"
            self.var_counter += 1

        return ast.copy_location(ast.Name(id=self.var_map[node.id], ctx=node.ctx), node)

    def visit_arg(self, node):
        # Normalize parameter names in function definitions
        if node.arg not in self.var_map:
            self.var_map[node.arg] = f"v_{self.var_counter}"
            self.var_counter += 1
        return ast.copy_location(ast.arg(arg=self.var_map[node.arg], annotation=node.annotation), node)

def get_traj_semantic_fingerprint(traj: List[Dict]) -> str:
    """
    Compute a code-semantic fingerprint for a trajectory.
    An AST removes differences in variable names, whitespace, indentation, and comments to compare code logic structure only.
    """
    canonical_actions = []
    for msg in traj:
        if msg.get('role') == 'assistant':
            content = msg.get('content', '')

            # Extract code blocks only
            code_blocks:List[str] = re.findall(r'```python\n(.*?)\n```', content, flags=re.DOTALL)
            if not code_blocks:
                code_blocks:List[str] = re.findall(r'```\n(.*?)\n```', content, flags=re.DOTALL)

            for code in code_blocks:
                try:
                    # 1. Convert to an abstract syntax tree
                    tree = ast.parse(code.strip())
                    # 2. Traverse and rename all nonglobal variables
                    tree = CodeCanonicalizer().visit(tree)
                    # 3. Regenerate canonical code (Python 3.9+ ast.unparse removes comments and normalizes formatting)
                    canonical_code = ast.unparse(tree)
                    canonical_actions.append(canonical_code)
                except Exception:
                    # If model-generated syntax errors prevent parsing, fall back to removing all whitespace
                    clean_code = re.sub(r'\s+', '', code)
                    canonical_actions.append(clean_code)

    # Concatenate canonical code from all steps into a single feature stream
    action_stream = "|||".join(canonical_actions)
    return hashlib.md5(action_stream.encode('utf-8')).hexdigest()


def get_result_traj_semantic_fingerprint(result: Dict) -> str:
    """Return and memoize the fingerprint of an immutable rollout result."""
    cached = result.get(TRAJECTORY_FINGERPRINT_FIELD)
    if isinstance(cached, str) and cached:
        return cached
    fingerprint = get_traj_semantic_fingerprint(result.get("trajectory", []))
    result[TRAJECTORY_FINGERPRINT_FIELD] = fingerprint
    return fingerprint


def balance_and_pad_batch(
    rollout_results: Dict[str, List[Dict]],
    target_size: int,
    mode: str = "neural",
    symbolic_threshold: float = 0.5,
    neural_threshold: float = 0.6,
    min_score_range: float = 1e-6,
    zero_loss_padding: bool = False,
) -> Dict[str, List[Dict]]:
        """
        [Data engineering] Shared padding and balancing logic

        Args:
            rollout_results: Raw trajectory dictionary {task_id: [ResultDict, ...]}
            target_size: Target group size (must be <= rollout_num)
            mode:
                - 'symbolic': [Strict] Require at least one success; construct a "1 success vs. (N-1) failures" contrast group.
                - 'neural': [Lenient] Retain high-scoring failures; score differences provide gradients.

        Returns:
            Dict: Balanced dictionary, with each list length exactly equal to target_size
        """
        balanced_dict = defaultdict(list)

        for tid, results in rollout_results.items():
            # [Safety check 1] Guard against an empty results list
            if not results: continue
            inactive = []
            if mode == "neural":
                # Failed rollouts may explicitly have no Sample. They cannot be
                # training candidates; ordinary zero-loss padding fills the slot.
                results = [result for result in results
                           if "training_sample" not in result or result.get("training_sample")]
                if not results:
                    continue
                inactive = [result for result in results if any(
                    not is_training_sample_valid(sample)
                    for sample in result.get("training_sample", [])
                )]
                results = [result for result in results if all(
                    is_training_sample_valid(sample)
                    for sample in result.get("training_sample", [])
                )]
                if not results:
                    # Preserve inactive placeholders without using their scores.
                    if inactive:
                        group = list(inactive[:target_size])
                        group.extend(clone_result_with_zero_loss(group[0], marker="zero_loss_padding")
                                     for _ in range(target_size - len(group)))
                        balanced_dict[tid] = group
                    continue
            # 1. Simple deduplication
            # Prevent four identical successes from yielding zero GRPO variance
            unique_map = {}
            for result_dict in results:
                traj_hash = get_result_traj_semantic_fingerprint(result_dict)
                current_score = result_dict.get('score', 0.0)

                if traj_hash not in unique_map or current_score > unique_map[traj_hash].get('score', 0.0):
                    unique_map[traj_hash] = result_dict

            # If too few remain after deduplication, restore duplicates to fill the batch
            candidates = list(unique_map.values())
            if not candidates: candidates = results

            # 2. Sort by descending score (best first)
            sorted_trajs = sorted(candidates, key=lambda x: x.get('score', 0.0), reverse=True)
            if not sorted_trajs: continue

            # 3. Separate positive and negative samples
            # =========================================================
            # Core change: separate positives and negatives with the relaxed symbolic_threshold
            # Even a small correct step (e.g., score >= 0.2) qualifies as a learnable positive anchor
            # =========================================================
            if mode == 'symbolic':
                successes = [t for t in sorted_trajs if t.get('success', False) or t.get('score', 0.0) >= symbolic_threshold]
                failures = [t for t in sorted_trajs if not (t.get('success', False) or t.get('score', 0.0) >= symbolic_threshold)]
            else:
                successes = [
                    t for t in sorted_trajs
                    if t.get('success', False) or t.get('score', 0.0) >= neural_threshold
                ]
                failures = [
                    t for t in sorted_trajs
                    if not (t.get('success', False) or t.get('score', 0.0) >= neural_threshold)
                ]

            selected_group = []

            # =========================================================
            # Mode A: Symbolic (Experience / Tool / Principle)
            # Strategy: strict mode requires a successful anchor
            # =========================================================

            if mode == 'symbolic':
                if not successes: continue
                # 1. Include the top success (anchor: show the model what is correct)
                selected_group.append(successes[0])

                # 2. Include the top failure (near-miss: reveal errors through contrast)
                if failures:
                    selected_group.append(failures[0])

                remaining_candidates = successes[1:] + failures[1:] if failures else successes[1:]

                needed_slots = target_size - len(selected_group)
                if needed_slots > 0:
                    selected_group.extend(remaining_candidates[:needed_slots])

                # # 1. Add the best successes (top N-1 anchors)
                # selected_success = successes[:target_size - 1]
                # selected_group.extend(selected_success)

                # # 2. Add the best failures (near-misses) for contrast
                # # Retain as many failures as possible for reflection, within target_size
                # # Strategy: retain at most target_size - 1 failures and at least one failure
                # slots_left = target_size - len(selected_success)

                # if failures:
                #     # Select the highest-scoring failures (near-misses)
                #     selected_group.extend(failures[:slots_left])
                # # 3. If failures are insufficient to fill the group, add remaining successes
                # # These remain high-quality data despite weaker contrast
                # if len(selected_group) < target_size and len(successes) > 1:
                #     selected_group.extend(successes[:target_size - len(selected_group)])
            # =========================================================
            # Mode B: Neural (Model Weights / RL)
            # Strategy: lenient mode requires only score differences
            # =========================================================

            elif mode == 'neural':
                # [Lenient rule] Discard all-zero groups
                top_score = sorted_trajs[0].get('score', 0.0)
                if top_score <= min_score_range and not successes:
                    logger.warning(f"task {tid} yieleds all near zero rewards, filtering")
                    continue

                # [Variance Strategy]
                # If all samples have the same score (e.g., 0.75), GRPO is ineffective.
                # If only 0.75-scoring data exists, score differences cannot be created.
                # Whenever scores differ (e.g., 0.75, 0.75, ..., 0.25), retain a lower-scoring sample.

                # 1. Always include the top sample (best)
                selected_group.append(sorted_trajs[0])
                # 2. Check whether scores differ
                scores = [t.get('score', 0.0) for t in sorted_trajs]
                has_variance = max(scores) - min(scores) > min_score_range

                remaining_slots = target_size - 1

                if has_variance and remaining_slots > 0:
                    # Include one worst-scoring sample to retain variance
                    # Do this only when enough samples exist
                    if len(sorted_trajs) >= target_size:
                        # Select top K-1 and bottom 1
                        # sorted_trajs is already in descending order
                        # selected_group already contains the top sample

                        # Add the next-best samples (top 2 through top K-1)

                        middle_slots = remaining_slots - 1
                        if middle_slots > 0:
                            selected_group.extend(sorted_trajs[1 : 1 + middle_slots])
                            # Add the worst sample (bottom 1)
                        selected_group.append(sorted_trajs[-1])
                    else:
                        # If fewer than target_size samples exist, retain all unchanged
                        # selected_group already contains the top sample in this case
                        selected_group.extend(sorted_trajs[1:])
                else:
                    # If scores have zero variance or variance is not required
                    # Select the top K directly
                    selected_group.extend(sorted_trajs[1:target_size])
            # =========================================================
            # 4. Padding for alignment
            # =========================================================

            if not selected_group: continue

            # Fill target_size exactly to avoid DataCollator batch assembly errors
            selected_group.extend(inactive[:max(0, target_size - len(selected_group))])
            while len(selected_group) < target_size:
                best_sample: Sample = selected_group[0]
                if zero_loss_padding:
                    clone = clone_result_with_zero_loss(
                        best_sample,
                        marker="zero_loss_padding",
                    )
                else:
                    clone = dict(best_sample)
                selected_group.append(clone)

            # Final truncation (double-check)
            balanced_dict[tid] = selected_group[:target_size]

        return dict(balanced_dict)
